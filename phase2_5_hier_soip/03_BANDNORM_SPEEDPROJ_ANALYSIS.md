# 03 — BandNorm and SpeedProj Mathematical Analysis and Scientific Critique

**Implementation**: `transform_bandnorm` ([hier_soip.py#L45-L75](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/hier_soip.py#L45-L75)) and `SpeedProjector` ([hier_soip.py#L78-L136](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/hier_soip.py#L78-L136)). Data: [e1_classification.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e1_classification.csv), [e1_wb_diagnostics.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e1_wb_diagnostics.csv).

---

## 1. Motivation: Cross-Speed Wear Logit Drift

Phase 2 established that although `Order48` retains strong linear separability between `Wear` and `Broken` across speeds (`A1_Cscaled_wb_only` achieves `wb_auc = 0.9894` on `test` and `0.9808` on `test_ood`), its raw Wear logit shifts systematically negative at higher speeds (`w_drift = -2.7277` from `20 Hz` to `35 Hz` on `source_oof`, `-0.7090` from `test` to `test_ood`), causing asymmetric `Wear -> Broken` errors (`test_ood` Wear recall `0.7140` vs Broken recall `0.9932`). `[Directly supported by experimental evidence]`

---

## 2. Formulations Tested

### A. BandNorm (Per-Window Within-Block Normalization)

Let $r \in \mathbb{R}_{\ge 0}^{48}$ denote `Order48`, reshaped as $6$ `(channel x frequency/order band)` blocks $b \in \{1..6\}$ of length $K=8$ orders, and $u_{b,j} = \log(1 + r_{b,j})$:

1. `band_center`: $\tilde{u}_{b,j} = u_{b,j} - \frac{1}{8}\sum_{k=1}^8 u_{b,k}$ (removes multiplicative gain $\alpha_b$ when $r_{b,j} \gg 1$, preserving relative harmonic profile).
2. `band_med_center`: subtracts block median $\operatorname{med}_k(u_{b,k})$ for impulse robustness.
3. `band_zscore`: $(\tilde{u}_{b,j}) / (\operatorname{std}_k(u_{b,k}) + 10^{-6})$ (removes block contrast scale too).
4. `band_rel_log`: $\log\big((r_{b,j} + 10^{-6}) / (\bar{r}_b + 10^{-6})\big)$ (exact log ratio).
5. `raw_plus_band_center`: concatenates $[u,\; \tilde{u}] \in \mathbb{R}^{96}$ so the linear WB node can balance invariant shape against residual absolute scale.

`[Supported by mathematical derivation]`

### B. SpeedProj (Source-Only Linear Speed Deconfounding)

On standardized training features $x_s \in \mathbb{R}^d$ with source speeds $s_i \in \{20, 25, 30, 35\}\text{ Hz}$ and labels $y_i \in \{0, 1\}$, `SpeedProjector` computes **pooled within-class** feature-speed covariances strictly on training data (never using `calib`/`test`/`test_ood` labels or features):

1. `orth_proj`: computes normalized cross-covariance direction $v_{\text{unit}} = g / \|g\|_2$ where $g = \sum_{c \in \{0,1\}} \mathbb{E}_c[(x_s - \bar{x}_c)(s - \bar{s}_c)]$, and projects $x_s \leftarrow x_s - (x_s^\top v_{\text{unit}}) v_{\text{unit}}$.
2. `speed_resid` & `speed_resid_ridge`: estimates the pooled within-class per-coordinate linear speed slope
   $$\beta_{\text{spd}} = \frac{\sum_{c \in \{0,1\}} \sum_{i \in c} (x_{s,i} - \bar{x}_c)(s_i - \bar{s}_c)}{\sum_{c \in \{0,1\}} \sum_{i \in c} (s_i - \bar{s}_c)^2 + \gamma N}, \qquad x_{\text{deconf}, i} = x_{s,i} - (s_i - \bar{s}_{\text{train}})\beta_{\text{spd}}$$
   At test time, known target shaft speed $s$ removes the extrapolated linear speed trend without using target labels. `[Supported by mathematical derivation]`

---

## 3. Empirical Results & Honest Scientific Critique (`all_valid`)

| Variant (`WB` Node) | `src_oof` Acc | `src_oof` WB AUC | `src_oof` WB NLL | `src_oof` `w_drift` | `test` Acc | `test` Wear Rec | `test_ood` Acc | `test_ood` Wear Rec | `test_ood` `w_drift` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_Cscaled_wb_only` | 0.9383 | 0.9849 | 0.1575 | -2.7277 | 0.9670 | 0.8913 | 0.9399 | 0.7133 | -0.7090 |
| `E1_BN_band_center` | 0.9337 | 0.9744 | 0.2049 | -2.2945 | **0.9730** | **0.9226** | 0.9459 | 0.7657 | -0.9016 |
| `E1_BN_zscore` | 0.9275 | 0.9638 | 0.2462 | -3.0340 | 0.9684 | 0.9103 | 0.9411 | 0.7408 | -1.0577 |
| `E1_BN_raw_plus_center` | **0.9388** | 0.9855 | 0.1553 | -2.9293 | 0.9678 | 0.8928 | 0.9403 | 0.7211 | -0.7774 |
| `E1_SP_orth_proj` | 0.9376 | 0.9827 | 0.1684 | -2.7086 | 0.9630 | 0.8738 | 0.9427 | 0.7347 | -0.6514 |
| **`E1_SP_ridge_g005`** | 0.9374 | **0.9862** | **0.1510** | **+0.7212** | 0.9661 | 0.8805 | 0.9476 | 0.7561 | **-0.3280** |
| **`E1_Comb_rawcenter_resid`** | 0.9374 | 0.9860 | 0.1527 | **+0.8502** | 0.9665 | 0.8815 | **0.9485** | **0.7611** | -0.3834 |
| `E1_Comb_center_resid` | 0.9324 | 0.9722 | 0.2145 | -1.4717 | 0.9722 | 0.9144 | 0.9494 | 0.7866 | -0.7542 |

### Two Direct Challenges to Initial Recommendations (§13)

1. **Challenge 1 — Pure BandNorm Fails Zero-Peeking Source OOF Selection**:
   Even though `E1_BN_band_center` looks impressive on read-only `test` (`0.9730`, Wear recall `0.9226`) and `test_ood` (`0.9459`), it **degrades `source_oof`** relative to `A1_Cscaled_wb_only` across every metric (`Acc 0.9383 -> 0.9337`, `WB AUC 0.9849 -> 0.9744`, `WB NLL 0.1575 -> 0.2049`). Why? Within a single operating condition, absolute log-order amplitude carries genuine Wear-vs-Broken energy separation (surface wear vs tooth-fracture impact amplitude); throwing it away (`band_center`, `zscore`, `rel_log`) discards in-domain separability! Keeping `raw_plus_band_center` preserves `source_oof` (`0.9388`, `WB NLL 0.1553`) without `source_oof` regression. `[Directly supported by experimental evidence]`

2. **Challenge 2 — Why `orth_proj` Fails While `speed_resid_ridge` Works**:
   Orthogonal rank-1 projection (`E1_SP_orth_proj`) ignores shaft speed at test time (`s` is unused) and merely deletes a single global axis in $\mathbb{R}^{48}$, leaving `w_drift = -2.7086` essentially unchanged! By contrast, **explicit speed residualization (`E1_SP_ridge_g005`)** uses known shaft speed $s$ to subtract $(s - \bar{s}_{\text{train}})\beta_{\text{spd}}$, reducing `w_drift` from `-2.73` to `+0.72` on `source_oof` and `-0.71` to `-0.33` on `test_ood`, while achieving the **lowest `source_oof` WB NLL (`0.1510`) and highest `source_oof` WB AUC (`0.9862`)**. `[Directly supported by experimental evidence]`

### Governance Conclusion
Under strict zero-peeking `source_oof` selection, `E1_SP_ridge_g005` (with `E1_Comb_rawcenter_resid` nearly tied) is the justified winner (`provenance.json`: `e1_winner_source_oof = "E1_SP_ridge_g005"`). Selecting pure `BandNorm` (`band_center`) solely because it scored `97.30%` on `test` would violate zero-peeking protocol. `[Directly supported by experimental evidence]`

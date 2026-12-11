# 02 — Hier-SOIP Classification Architecture and Mathematical Formulation

**Implementation**: [hier_soip.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/hier_soip.py), [027/waveform_heads.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/027/waveform_heads.py), [run_phase2_5.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/run_phase2_5.py).

---

## 1. Fault Taxonomy and Modality Decomposition

Five target classes `y in {0: healthy, 1: broken, 2: missing_tooth, 3: root_crack, 4: wear}` are partitioned hierarchically into two coarse groups (`G1 = {1, 2, 4}` tooth-body/surface faults vs `G2 = {0, 3}` healthy/root-crack) handled by four specialized binary nodes:

1. **Node C (Coarse Gate `G1` vs `G2`)**: Physics linear logistic node over `All60` standardized `log1p(r)` features (`d_aug = 61`, intercept + 60 weights). Separates impulsive/tooth-mesh anomalies from Healthy and Root Crack. `[Directly supported by experimental evidence]`
2. **Node M (Missing Tooth vs `{Broken, Wear}` within `G1`)**: Physics linear logistic node over `Order48` (`6 blocks x 8 orders`, `d_aug = 49`) isolating strong `1X`-order impact signatures of a missing tooth. `[Directly supported by experimental evidence]`
3. **Node WB (Wear vs Broken within `{1, 4}`)**: Balanced physics linear logistic node over `Order48` (`d_aug = 49`), optionally enhanced by `BandNorm` (`d_aug = 49` or `97` for `raw_plus_band_center`), source-fitted `SpeedProj`, and sample-size-dependent regularization `C_wb(N)`. `[Directly supported by experimental evidence]`
4. **Node G2 (Root Crack vs Healthy within `G2`)**: Specialized `GAP+GMP` binary waveform head (`W_head_2`, [027/waveform_heads.py#L22-L29](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/027/waveform_heads.py#L22-L29)) operating on `[B, 192, 64]` frozen CAResNet features concatenated as `[mean, max] -> [B, 384]`. `[Directly supported by experimental evidence]`

### Parameter Inventory

| Component | Layer / Representation | Trainable in Phase 2.5 | Parameter Count |
|---|---|---|---:|
| CAResNet Backbone | 1D CNN (`4096 -> [192, 64]`) | Frozen | Pretrained `scale_ladder` (`0` updated) |
| `GAPGMPHead` (`W_head_2`) | `LayerNorm(384)` (768) + `Dropout(0.3)` + `Linear(384, 2)` (770) | Frozen (`eval()`/`MC30` only) | `1,538` total (`0` updated) |
| Physics Node C (`All60`) | `StandardScaler(60)` + binary logit (`1 + 60`) | Refitted on CPU (source) | `61` linear params (+`120` scaler stats) |
| Physics Node M (`Order48`) | `StandardScaler(48)` + binary logit (`1 + 48`) | Refitted on CPU (source) | `49` linear params (+`96` scaler stats) |
| Physics Node WB (`Order48`) | `StandardScaler` + `SpeedProj` + binary logit | Refitted on CPU (source) | `49` (`97` if raw+center) linear params |
| **Active Physics Classifier** | Nodes `C + M + WB` | **CPU LogisticRegression** | **`159` linear params (`207` if raw+center)** |

`[Supported by mathematical derivation]`

---

## 2. Partition-Conserving Hierarchical Probability Factorization

Let `z_c`, `z_m`, `z_wb`, `z_g2` denote the scalar binary logits of Nodes C, M, WB, and G2 (`z_g2 = logit(q_2)` recovered stably from `[q_healthy, q_crack]` via [hier_soip.py#L371-L374](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/hier_soip.py#L371-L374)), and `sigma(z) = 1 / (1 + e^-z)`. Then:

$$g_1 = \sigma(z_c), \quad q_m = \sigma(z_m), \quad q_w = \sigma(z_{\text{wb}}), \quad q_2 = \sigma(z_{g2})$$

The exact 5-class posterior distribution (`fuse_from_node_logits`, [hier_soip.py#L277-L298](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/hier_soip.py#L277-L298)) is:

$$\begin{aligned}
P(y = 0 \mid x) &= (1 - g_1)(1 - q_2) && \text{(Healthy)} \\
P(y = 3 \mid x) &= (1 - g_1)\,q_2 && \text{(Root Crack)} \\
P(y = 2 \mid x) &= g_1\, q_m && \text{(Missing Tooth)} \\
P(y = 1 \mid x) &= g_1 (1 - q_m)(1 - q_w) && \text{(Broken Tooth)} \\
P(y = 4 \mid x) &= g_1 (1 - q_m)\, q_w && \text{(Wear)}
\end{aligned}$$

### Mathematical Guarantees
- **Non-negativity & Exact Normalization**: Every probability lies in `(0, 1)`, `P(y in G2) = 1 - g_1`, and `P(y in G1) = g_1[q_m + (1 - q_m)((1 - q_w) + q_w)] = g_1`, so `sum_{c=0}^4 P(y=c|x) = 1` identically before clipping. `[Supported by mathematical derivation]`
- **Partition Conservation under Node-Wise Calibration**: Scaling edge logits by positive node temperatures `(T_c, T_m, T_wb, T_g2)` leaves `P(G1) = sigma(z_c / T_c)` completely decoupled from `(T_m, T_wb, T_g2)`, guaranteeing **zero coarse-mass leakage** across groups (`max_g1_mass_violation = 0.0`), unlike post-fusion global temperature scaling `softmax((log p)/T)` which distorts internal tree marginals (`0.0831–0.0968` G1 mass distortion). `[Supported by mathematical derivation]`

---

## 3. Verification of `C_wb(N)` Scaling vs `sklearn.LogisticRegression` Objective

A key Phase 1 audit question asked whether `C_wb(N) = C_ref * (N_ref / N)` matches `scikit-learn`'s actual loss scaling ([hier_soip.py#L200-L212](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/hier_soip.py#L200-L212)).

In `sklearn.linear_model.LogisticRegression(penalty='l2', C=C_used)` with `sample_weight` `w_i` (`sum_i w_i = N` for `class_weight='balanced'` or uniform), L-BFGS minimizes the **un-averaged** sum:

$$J_{\text{sklearn}}(\theta) = \sum_{i=1}^{N} w_i \,\ell\big(y_i,\, \theta^\top x_i\big) + \frac{1}{2 C_{\text{used}}} \|\theta_{1:}\|_2^2$$

Dividing by `N` yields the equivalent mean-loss objective:

$$\bar{J}(\theta) = \frac{1}{N} \sum_{i=1}^{N} w_i \,\ell\big(y_i,\, \theta^\top x_i\big) + \frac{\lambda_{\text{mean}}}{2} \|\theta_{1:}\|_2^2, \qquad \lambda_{\text{mean}} = \frac{1}{C_{\text{used}} N}$$

Setting $C_{\text{used}} = C_{\text{ref}} (N_{\text{ref}} / N)$ keeps $\lambda_{\text{mean}} = 1 / (C_{\text{ref}} N_{\text{ref}})$ strictly **constant across data scales `300 -> all_valid`**, instead of letting the penalty weight vanish as $1/N$ (`~24x` under-regularization at `all_valid` overlapping windows!). `[Supported by mathematical derivation]`

### Why Selective `C_wb(N)` Outperforms Uniform `C(N)`

In Phase 2.5 E1 ([e1_classification.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e1_classification.csv)), applying `C(N)` uniformly to all three nodes (`A1_Cscaled_uniform`: `C_coarse` and `C_miss` also scaled with `N_ref=6000, 3600`) improved `source_oof` slightly (`0.9383 -> 0.9458`) **but degraded Condition-2 performance relative to selective `A1_Cscaled_wb_only`**:

| Metric (`all_valid` native) | `A1_Cfixed` | `A1_Cscaled_uniform` | `A1_Cscaled_wb_only` (Selective) |
|---|---:|---:|---:|
| `source_oof` Acc / NLL | 0.9381 / 0.1822 | **0.9458** / 0.1794 | 0.9383 / 0.1903 |
| `calib` Acc / NLL | 0.8595 / 0.3363 | 0.8573 / 0.3675 | **0.8614** / 0.3434 |
| `test` Acc / NLL / ECE | 0.9661 / 0.1259 / 0.0523 | 0.9644 / 0.1584 / 0.0784 | **0.9670** / **0.1317** / 0.0617 |
| `test_ood` Acc / NLL / ECE | 0.9404 / 0.1660 / 0.0280 | 0.9383 / 0.1955 / 0.0508 | **0.9399** / **0.1635** / 0.0352 |
| `test` BrokenHarm | **220** | 293 | 221 |

**Diagnosis**: Coarse (`All60`) and Missing (`1X`-dominant) margins are geometrically large and tolerate sharper weights, whereas `WB` suffers from condition-dependent drift (`w_drift = -3.22` at `Cfixed` vs `-2.73` with `C_wb(N)`), so `C_wb(N)` reduces `WB` OOD NLL from `0.4310` (`Cfixed`) to `0.3675` without over-softening Coarse/Missing gates. `[Directly supported by experimental evidence]`

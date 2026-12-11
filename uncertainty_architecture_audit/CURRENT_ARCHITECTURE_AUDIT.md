# Current Architecture Audit: Verified Code, Tensors, Outputs, and Data Flow

Every architecture detail below was verified directly against source files and saved binary artifacts (`W_full.pt`, `gapgmp_full.pt`, `physics_v2.npz`, `reassess_16rev_v2.npz`, `shift_detectors.npz`, `inference_v2.py`, and `windgear/models/caresnet.py`).

## 1. Authoritative Component Inventory

1. **Waveform Backbone (`CAResNet`, [caresnet.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/windgear/models/caresnet.py) & `W_full.pt`)**:
   - `build_model("caresnet", in_channels=1, num_classes=5, length=4096)` produces `92` weight tensors (`829,613 B`).
   - Channel-concatenating `ResECABlock`s (outputs concatenate `[g, x]` along channel dim: `stage1 -> 48 ch`, `stage2 -> 48 ch`, `stage3 -> 192 ch`) with `ChannelNorm` (`LayerNorm` over channel dim per time step) and `ReLU` ECA (`Conv1d(1,1,k)`).
   - **Critical Verification**: `self.dropout` in `W_full.pt` is `nn.Identity()` (`dropout = 0.0`). There are **no** trained dropout layers inside `CAResNet`; injecting test-time dropout invalidates intermediate activations (`025-A0` collapsed on `test`: `64.67%`, `wear_r = 0.0%`).
   - 5-class head: `Flatten` (`192 * 64 = 12,288`) $\rightarrow$ `fc.weight [5, 12288]` + `fc.bias [5]`.

2. **Specialized G2 Head (`_GAPGMPHead`, [inference_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/inference_v2.py) & `gapgmp_full.pt`)**:
   - `4` tensors (`8,773 B`): `LayerNorm(384)` (`weight/bias [384]`) $\rightarrow$ `Dropout(p=0.3)` (trained actively during Branch `027-A` and `full_data_study` head training) $\rightarrow$ `Linear(384, 2)` (`weight [2, 384]`, `bias [2]`), `1,538` trainable parameters.
   - `027/waveform_heads.py` also defines `AttnPoolHead` (`6,979` params), `RegFlattenHead`, and `GAPHead` (trained checkpoints exist in `027/outputs/formal_20261210/A/` for 300-win; **Phase 3/4 production uses ONLY `gapgmp_full.pt`**).

3. **Repaired Hierarchical Physics Branch (`R1` / `R4`, [repairs.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/repairs.py) & `physics_v2.npz`)**:
   - **Node C (`G1` vs `G2`)**: `A2b_Dimless58` (`59` params = intercept + 58 standardized features: 48 `log1p(order)` + 6 per-channel envelope band ratios + 4 `log1p(crest/kurtosis)`). In `R1_NodeC_Repair_Only`, Node W retains linear `SpeedProj`; in **`R4_Combined_Joint_Unc`** (selected v2.0.0), Node W uses `B4_TanhShrink_k05` ($\Delta_{\max}=7.5, \beta_{\text{shrink}}=0.5$).
   - **Node M (`Missing` vs `Broken/Wear`)**: `Order48` (`49` params), `SpeedProj=none`.
   - **Node W (`Wear` vs `Broken`)**: `Order48` (`49` params), `class_weight="balanced"`, `C_wb(N) = 0.1*(2400/N)`, `B4_TanhShrink_k05`.
   - **Parameter Covariances**: `Hybrid CR1 + Fixed-Prior Nullspace` ($\alpha_0 = 10.0$) sampling factors `c_fac (59, 79)`, `m_fac (49, 61)`, `w_fac (49, 57)`.

4. **Informational Shift Detectors (`shift_detectors.npz`)**:
   - Class-conditional Ledoit-Wolf Mahalanobis precision on `log1p(phys60)` (`phys_prec [60, 60]`, `phys_mus [5, 60]`) and `pooled_gapgmp` (`wave_prec [384, 384]`, `wave_mus [5, 384]`).

---

## 2. Intermediate Representation & Uncertainty Sufficiency Audit

*(All inference passes run under `torch.no_grad()` / `torch.inference_mode()` unless explicitly enabled.)*

| Tensor / Representation | Shape | Saved / Accessible at Inference? | Retains Gradients? | Stochastically Samplable? | Sufficient for Uncertainty Estimation? |
|---|---|---|---|---|---|
| `raw_2ch` | `[T, >=2]` (~`1.44e7 x 2`) | Loaded in memory | No | No | Input signal only; no label/parameter semantics. |
| `windows` | `[N, 1, 4096]` (`N~7,100`/file) | Extracted in RAM | No | No | Raw segments only. |
| `stem / stage1 / stage2` | `[B,16,1024]` / `[B,48,1024]` / `[B,48,256]` | Internal to `forward_feature_map` | No (`eval`+`no_grad`) | **No** (`dropout=0.0`) | Intermediate deterministic CNN states only. |
| `fmap` | `[B, 192, 64]` | Accessible via `forward_feature_map` | Only if outside `no_grad` | **No** (`dropout=0.0`) | Shared spatial-temporal map; contains peak+mean information prior to pooling. |
| `w5_logits` / `w5_probs` | `[N, 5]` | Accessible (disagreement ref `W5`); probs saved in `SL`/`P4` caches | No | **No** (`dropout=0.0`) | Deterministic softmax **only** (entropy & `d_js`/`delta_g1` conflict, NOT epistemic variance). |
| `pooled_gapgmp` | `[N, 384]` | Cached (`pooled_gapgmp_all_valid.npz`, `holdout_40_55_bundle.npz`) & live | Easily w/ `requires_grad` on head | **No** deterministically; input to `Dropout(0.3)` | Sufficient for Mahalanobis shift (`wave_prec`), **head-only MC Dropout (`G2`)**, and last-layer Laplace (`384x384`). |
| `dz_g2_det` / `dz_g2_mc` | `[N]` / `[M, N]` (`M=128`) | `dz_g2_det` cached; `dz_g2_mc` sampled live via locked Bernoulli masks | Differentiable w.r.t. head | **Yes** (`Dropout(0.3)` locked across windows) | Encodes epistemic **G2-only** parameter uncertainty (`U_epi_g2`, `sigma_z_g2`), blind to G1. |
| `phys8_60` | `[N, 60]` (`float32`) | Cached (`phys8`) & extracted live | No | No | Sufficient for Mahalanobis (`phys_prec`) & input to Nodes C/M/W. |
| `dimless58` / `order48` | `[N, 58]` / `[N, 48]` | Computed deterministically in `_node_design_matrix_v2` | Linear model `theta` analytically diff. | Via posterior `theta^(m)` sampling | Exact input design matrices $x_b$ for `Hybrid CR1+FPNull` parameter uncertainty. |
| `zc_m`, `zm_m`, `zw_m` | `[M, N]` (`M=128`) | Sampled live via antithetic `thetas` | Exact linear Gaussian draws | **Yes** (`cov`, `fac` in `physics_v2.npz`) | **Primary epistemic uncertainty driver** for G1/G2 & Wear/Broken/Missing boundaries. |
| `p_m` / `p_mean` | `[M, N, 5]` / `[N, 5]` | `p_mean` in `InferenceReport.window_predictions["probs"]` | No | **Yes** (induced by 4-node draws) | Sufficient for window $H$, epistemic MI $U_{\text{epi}}$, $\text{SNR}_z$, and calibration. |
| `P_r_draws` / `P_r_mean` | `[M, 5]` / `[5]` | `record_probabilities` saved; `P_r_draws` consumed by Policy v2 | No | **Yes** (same-draw tail-risk pooling) | Sufficient for record $H_r$, $U_{\text{epi}, r}$, and $R_{\text{acc}, q90}$ risk decisions. |
| `phys16_60` | `[24, 60]` | Cached (`phys16`) & computed live on trigger | No | Feeds `reassess_16rev_v2.npz` | Enables longer-horizon 16-rev physics epistemic reassessment. |

---

## 3. Complete Data-Flow Diagram with Valid Uncertainty Injection Points

```mermaid
flowchart LR
    Raw["Raw 2-Ch Signal + speed_hz"] --> Win["Windows [N, 1, 4096]"]
    Raw --> P8["Centered 8-Rev Physics phys8 [N, 60]"]
    Raw -. "If Policy R2A-D triggers" .-> P16["16-Rev Physics phys16 [24, 60]"]

    Win --> BB["CAResNet Backbone (dropout=0.0) -> fmap [N, 192, 64]"]
    BB --> W5["Frozen fc(12288->5) -> w5_probs [N, 5] (Deterministic Only)"]
    BB --> Pool["GAP+GMP -> pooled [N, 384]"]

    Pool -. "UNCERTAINTY 1a: Wave Mahalanobis d_wave" .-> Shift["Informational Telemetry (raw_shift_gating=False)"]
    P8 -. "UNCERTAINTY 1b: Phys Mahalanobis d_phys" .-> Shift

    Pool --> LN["LayerNorm(384) eval()"] --> Drop["UNCERTAINTY 2: Locked MC Dropout(p=0.3, M=128) -> zg2_m"]
    P8 --> Design["Node C (Dimless58), Node M (Order48), Node W (Order48+Tanh)"] --> Hyb["UNCERTAINTY 3: Hybrid CR1+FPNull Antithetic Draws (M=128) -> zc_m, zm_m, zw_m"]

    Drop --> Fuse["Draw-by-Draw Node-Calibrated Factorization (T_calib) -> p_m [M, N, 5]"]
    Hyb --> Fuse
    Fuse --> WinU["Window Metrics: p_mean, H, U_epi (MI), SNR_z"]
    Fuse --> Agg["Same-Draw Tail-Risk Aggregation -> P_r_draws [M, 5], H_r, U_epi_r, R_acc_q90"]
    W5 -. "UNCERTAINTY 4: Conflict d_js, delta_g1" .-> Pol["Policy v2 (ACCEPT / REASSESS / HUMAN_REVIEW)"]
    Agg --> Pol
    P16 --> Pol
```

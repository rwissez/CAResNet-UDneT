# Final Model Specification (`hier-soip-unified-wt-planetary` v2.0.0)

Source artifacts: [model_config_v2.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/model_config_v2.json), [calibration_v2.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/calibration_v2.json), [policy_config_v2.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/policy_config_v2.json), [artifact_manifest.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/artifact_manifest.json).

## 1. Signal & Kinematic Scope

- **Inputs**: 2-channel raw vibration `[T, >=2]` ( `.mat/.npy/.npz/.csv` or `ndarray`), user-supplied rotational speed `speed_hz > 0`, sampling rate `fs > 12,600 Hz` (default `48,000 Hz`). Raw tachometer decoding is unsupported (`null`).
- **WT-Planetary Kinematics**: `fault_order = 3.125`, `carrier_order = 0.21875`, envelope bandpass `[400–1300, 1300–3700, 3700–6300] Hz`.
- **Windowing**: `length = 4096`, `stride = 2048` on channel 0 for waveform CNN; centered `8`-revolution angle-domain resampling (`2048` pts/rev) for initial physics features; `24` segments of `16`-revolution resampling for reassessment.
- **Canonical 5-Class Order**: `["healthy", "broken", "missing_tooth", "root_crack", "wear"]`; `G1 = {broken, missing_tooth, wear}`, `G2 = {healthy, root_crack}`.

## 2. Classification & Calibration Architecture (`R4_Combined_Joint_Unc`)

| Component | Exact Configuration | Fitted Split |
|---|---|---|
| Waveform Backbone `W_full.pt` | Frozen 1D `CAResNet` (`829,613 B`), eval mode, outputs `[N, 5]` `W5` probs & `[N, 384]` `GAP+GMP` | Condition 1 (`20–35 Hz`) |
| Waveform `G2` Head `gapgmp_full.pt` | `LayerNorm(384) -> Dropout(0.3) -> Linear(384, 2)` (`8,773 B`), predicts `z_g2 = logit P(root_crack | G2)` | Condition 1 (`20–35 Hz`) |
| Node C (`G1` vs `G2`) | `A2b_Dimless58`: `log1p(Order48)` + 6 per-channel envelope band ratios (`e_b / sum e_j`) + 4 `log1p(crest/kurtosis)`; `SpeedProj=none`, `C=0.1` | Condition 1 (`20–35 Hz`) |
| Node M (`Missing` vs `Broken/Wear`) | `log1p(Order48)`, `SpeedProj=none`, `C=0.1` | Condition 1 (`20–35 Hz`) |
| Node W (`Wear` vs `Broken`) | `log1p(Order48)`, `class_weight="balanced"`, `C_wb(N) = 0.1 * (2400 / N)`, **`SpeedProjectorV2(mode="tanh", delta_max=7.5, beta_shrink=0.5, ridge_gamma=0.05)`** | Condition 1 (`20–35 Hz`) |
| 8-Rev Node-Wise Calibration | `T_coarse=1.37218`, `T_miss=0.81716`, `T_wb=1.12672`, `b_wb=0.0`, `T_g2=3.74461` | `calib` (`20 Hz`, Cond 2 MAP) |
| 16-Rev Node-Wise Calibration | `T_coarse=0.55699`, `T_miss=0.25000`, `T_wb=0.25000`, `b_wb=0.0`, `T_g2=0.25000` | `calib` (`20 Hz`, Cond 2 MAP) |

Hierarchical 5-class probability factorization per draw $m \in \{1,\dots,128\}$:
$$P^{(m)}(y) = \Big[(1 - g_1^{(m)})(1 - q_2^{(m)}),\; g_1^{(m)}(1 - q_M^{(m)})(1 - q_W^{(m)}),\; g_1^{(m)} q_M^{(m)},\; (1 - g_1^{(m)}) q_2^{(m)},\; g_1^{(m)}(1 - q_M^{(m)}) q_W^{(m)}\Big]$$
with $\bar{P} = \frac{1}{M}\sum_{m=1}^M P^{(m)}$.

## 3. Uncertainty Quantification & Covariance Diagnostics

- **Physics Parameter Uncertainty**: `Hybrid CR1 + Fixed-Prior Nullspace` ($\alpha_0 = 10.0$) with antithetic $M=128$ sampling:
  - 8-rev `physics_v2.npz`: Node C (`d=59, rank=59, cond=1,522.87`), Node M (`d=49, rank=49, cond=6,826.30`), Node W (`d=49, rank=49, cond=17.34`).
  - 16-rev `reassess_16rev_v2.npz`: Node C (`d=59, rank=59, cond=9.20e8` — flat Fisher direction due to `480` segments), Node M (`d=49, rank=49, cond=380.15`), Node W (`d=49, rank=49, cond=16.03`).
- **Waveform Uncertainty**: Recording-coherent locked Bernoulli masks (`p=0.3`, `M=128`) across all windows in the recording with `LayerNorm` frozen in `eval()`.
- **Outputs**: Predictive entropy $H$, epistemic MI $U_{\text{epi}} = H - \mathbb{E}_m[H^{(m)}]$, and boundary-margin normalized $\text{SNR}_z$.

## 4. Recording Aggregation & Policy v2 (`phase4-policy-v2.0.0`)

- **Aggregation**: `tail_risk_aware` ($0.80 \cdot \bar{P}_m + 0.20 \cdot \bar{P}_{m,\text{worst 20\%}}$), with conservative upper epistemic quantile $R_{\text{acc}, q90} = Q_{0.90}(\text{Cost}^{(m)})$ under assumed cost matrix (`healthy` FN `[8..12]`, `C_REVIEW=1.5`, `C_REASSESS=0.25`).
- **Decision Flow**: `R1` (`R_q90 > 2.50 & H_r > 0.85 -> HUMAN_REVIEW`); `R2A–R2D` (`R_q90 > 1.50`, `snr_q10 < 1.50 & R_q90 > 0.35`, `d_js > 0.20 or dg1 > 0.25`, `H_r > 0.45 -> REASSESS`); post-reassessment requires **all** of: `R_q90 <= 1.50`, `H_r <= 0.55`, no `G1_BLOCK_ACCEPT_G2_WAVEFORM_CONFLICT`, and no `G2_BLOCK_ACCEPT_POST_REASSESS_DISAGREEMENT`. Raw shift distances remain informational only (`raw_shift_gating = false`).

## 5. Frozen `model_bundle_v2/` Artifact Manifest (SHA-256)

| File | Size (Bytes) | SHA-256 |
|---|---:|---|
| `calibration_v2.json` | 386 | `6fce8fa7b084150c0afbed5a20990223f6b098bbeff1b9b7fcb59c8d5f6fa5fa` |
| `checkpoints/W_full.pt` | 829,613 | `1ec41a59579ba3b8b7864e5cbc12ed18968ed0790483bda8fd5d60a9857441a8` |
| `checkpoints/gapgmp_full.pt` | 8,773 | `90290f1b30dfb5e2ae1760b48339088d9edc1cc1753e6609f0bdfacd0876fb2d` |
| `model_config_v2.json` | 5,428 | `b9af1ac4607f3df9762c39de8af13e3a73a07245e94325ef8cee1b630a742e5c` |
| `physics_v2.npz` | 132,716 | `30d51a4dd1b3ef8901dd21c69444b79f23786637f669405e0ddd0a28ee0b74c8` |
| `policy_config_v2.json` | 946 | `80214d1f20bd91e11715e712f1cfc38b6f0e517af169d21ecd530943fd8e854e` |
| `reassess_16rev_v2.npz` | 133,136 | `9badce53076c759911f43213672d9e86a99efc96e69349cacb7e887b145ac991` |
| `schema_v1.json` | 791 | `ec64fa058960f0458ed381c4db083498eb7d457d9186531e260e3750bb9617e1` |
| `shift_detectors.npz` | 1,172,027 | `218ec8ccf36b82c8273f7cd31617fda2fbf23e8006f0b56d4efaa8b54f5b567c` |

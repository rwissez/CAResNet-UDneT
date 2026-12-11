# 02 — Phase 3 Unified Architecture (`HierSOIP-Unified-v1.0.0`)

**Implementation**: [unified_model.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/unified_model.py), [inference_pkg/engine.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/engine.py), [model_bundle/model_config.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/model_bundle/model_config.json).

---

## 1. Unified Classification, Uncertainty, and Recording Architecture

The Phase 3 model (`hier-soip-unified-wt-planetary` `v1.0.0`) keeps only the components verified across Phase 2.5 and Phase 3 matched controls, dropping unvalidated complexity (`BandNorm`-only normalization that harmed `source_oof`, learned `b_wb` calibration bias that overfitted `calib`, and hard Mahalanobis shift gating):

### A. Classification Branch
1. **Waveform Backbone (Frozen)**: 1D `CAResNet` (`length = 4096`, `stride = 2048`, per-window z-normalization), producing `[B, 192, 64]` feature maps (`140,458` feature extractor params; `201,903` full backbone incl. `fc` used read-only for `D_JS` disagreement).
2. **Specialized Waveform Head (`W_head_2`, Frozen)**: `GAP+GMP` concatenation (`[mean, max] -> [B, 384]`), `LayerNorm(384) -> Dropout(0.3) -> Linear(384, 2)` (`1,538` params), governing `G2 = {0: healthy, 3: root_crack}` via logit $z_{g2}$.
3. **Invariance-Decoupled Physical Nodes (`159` linear params total)**:
   - **Coarse Node (`C`, `All60`, `61` params)**: `G1 = {1, 2, 4}` vs `G2 = {0, 3}`, `C = 0.1`, `log1p`, `StandardScaler`.
   - **Missing Node (`M`, `Order48`, `49` params)**: `2: missing_tooth` vs `{1: broken, 4: wear}` within `G1`, `C = 0.1`.
   - **Wear-vs-Broken Node (`WB`, `Order48 + SpeedProj`, `49` params)**: `4: wear` vs `1: broken` within `{1, 4}`, `class_weight="balanced"`, selective $C_{\text{wb}}(N) = 0.1 \times (2400/N)$ (`0.007405` at `all_valid` $N=32{,}410$ WB windows), and source-only linear `SpeedProj(speed_resid_ridge, gamma=0.05)`.
4. **Frozen MAP Node-Wise Calibration (`node_wise_no_bias`)**: Fitted once strictly on deterministic `calib` MAP logits ([calibration.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/model_bundle/calibration.json)):
   `T_coarse = 1.99856`, `T_miss = 0.81716`, `T_wb = 1.30799`, `b_wb = 0.0`, `T_g2 = 3.74461`. `[Directly supported by experimental evidence]`

### B. Uncertainty Branch (`M = 128` Coherent Draws)
1. **Physics Node Parameter Uncertainty (`hybrid_cr1_fp_null`, $\alpha_0^* = 10.0$)**: Antithetic draws $\theta_k^{(m)} = \theta_{k,\text{MAP}} + F_{\text{hyb},k} \xi^{(m)}$ (`64` $+\xi$ paired with `64` $-\xi$ per node $k \in \{c, m, w\}$), shared coherently across every window of recording $r$.
2. **Waveform G2 Epistemic Uncertainty (Recording-Coherent Locked MC Dropout)**: Keeping `CAResNet` and `LayerNorm(384)` strictly in `.eval()`, draws `M = 128` fixed Bernoulli dropout masks (`p = 0.3`, rescaled by $1/(1-p)$) and applies draw $m$'s identical mask across all windows of recording $r$.
3. **Propagated Quantities**: Draw-wise 5-class probabilities $P^{(m)}$, predictive entropy $H_{\text{pred}}$, mutual information $U_{\text{epi}}$, RMS probability dispersion $\sigma_P$, active-path logit `SNR_z`, and cross-branch disagreement (`D_JS`, `delta_g1`). `[Supported by mathematical derivation]`

### C. Recording-Level Aggregation & Live 16-Rev Reassessment Branch
1. **Primary Recording Aggregator**: Same-draw `tail_risk_aware` ($0.80 \bar{P}^{(m)}_r + 0.20 \bar{P}^{(m)}_{r,\text{tail}, q80}$) yielding conservative recording expected risk $R_{\text{acc}}$ and epistemic 90th-percentile cost $R_{\text{acc}, q90}$.
2. **Real 16-Revolution Reassessment Tool**: On-demand extraction of `K = 24` evenly spaced `16`-rev (`0.0625X` resolution) `60`-dim segments fed into source-trained 16-rev `HierSOIPPhysics` (`C=0.1` + `SpeedProj ridge gamma=0.05` + `hybrid_cr1_fp_null`) pooled equally in log-odds space with multi-window 8-rev evidence (`0.5 * z8_bar + 0.5 * z16_bar`) and locked G2 MC draws. `[Directly supported by experimental evidence]`

---

## 2. Parameter Count & Single-Recording Engineering Cost (`W2_25.MAT`, `7,055` Windows)

From [engineering_cost_benchmark.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/engineering_cost_benchmark.json) and live CLI benchmark ([cli_example_W2_25.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/cli_example_W2_25.json)):

| Component / Stage | Parameter Count | Latency (RTX 5060 GPU / 8 CPU workers) | Latency (CPU Backbone) | Memory / Notes |
|---|---:|---:|---:|---|
| `CAResNet` Feature Extractor | `140,458` | `0.8453s` | `3.3811s` | `502.76 MB` peak CUDA VRAM |
| `GAPGMPHead` (`W_head_2`) | `1,538` | (included in `~1.38s` live CLI waveform+MC) | `< 0.1s` | `LayerNorm(384)` (768) + `Linear(384, 2)` (770) |
| Physics 3 Linear Nodes (`C + M + WB`) | `159` | `13.82s` (8-rev signal extraction, 8 CPU workers) | `13.82s` | `166.0 MB` Python traced RAM (`M=128` fusion `0.4429s` cached / `3.91s` w/ I/O) |
| Optional 16-Rev Reassessment (`24` segs) | `159` | `0.2987s` (only when triggered) | `0.2987s` | Extra `0.3s` per flagged recording |
| **Active Unified Parameters** | **`142,155`** (`+61,445` unused `W5.fc` for `D_JS`) | **`19.61s` end-to-end raw `.MAT` -> JSON** | `~22s` | Full 301s recording (`7,055` windows) `[Directly supported by experimental evidence]` |

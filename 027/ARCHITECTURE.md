# Branch 027 Architecture Diagram & Component Specifications

```mermaid
flowchart TD
    RAW["FROZEN INPUT: .MAT Signal (ch0, ch1, 48 kHz)"] --> WIN["Windowing 4096/2048 [B, 1, 4096] (per-window z-score)"]
    RAW --> PHYS["FROZEN: 60-dim 8-Rev Physics Features u_p = log1p(x_p) [N, 60]"]

    PHYS --> P_C["NEW (027-D1): P_coarse LogisticRegression (60->2, trained on all 20 files)"]
    PHYS --> P_T3["NEW (027-D1): P_tooth3 LogisticRegression (60->3, trained on G1={1,2,4} 12 files only)"]
    PHYS --> P_CTRL["CONTROL (027-D0): Frozen 5-Class P Restricted to G1/G2 & {1,2,4}"]

    P_C --> G1["g1 = P(G1 | x_p) [N]"]
    P_C --> G2["g2 = 1 - g1 = P(G2 | x_p) [N]"]
    P_T3 --> QT["q_tooth [N, 3]: P(broken, missing_tooth, wear | G1)"]

    WIN --> STEM["FROZEN: CAResNet stem + stage1 + stage2 (18,820 params) -> [B, 48, 256]"]
    STEM --> ST3["CAResNet stage3 (121,638 params): Frozen (027-A) / Unfrozen (027-B/C) -> F [B, 192, 64]"]

    ST3 --> POOL["NEW (027-A/B/C): Temporal Pooling Selector (AttnPool 6.5K / GAP+GMP 1.5K / RegFlatten 49K / GAP 770)"]
    POOL --> WH2["NEW: Specialized Binary Head W_head_2 -> [B, 2] (G2 ground-truth labels: H vs R)"]
    ST3 -->|"027-C Multi-Task Aux Branch"| FC5["RETAINED (027-C): 5-Class Head fc_5 (Flatten 12288->5, all 20 files)"]

    WH2 --> QW2["q_W2 [N, 2]: P(healthy, root_crack | G2)"]

    G1 --> FUSE{"027-E Hierarchical Fusion: Soft Product (Primary) vs Hard Switch (Control)"}
    G2 --> FUSE
    QT --> FUSE
    QW2 --> FUSE

    FUSE -->|"c in {1,2,4}: g1 * q_tooth(c)"| P5["5-Class Hierarchical Posterior p_hier [N, 5]"]
    FUSE -->|"c in {0,3}: g2 * q_W2(c)"| P5

    P5 --> CAL["NEW: Post-Fusion Scalar Temperature Scaling T_post (calib only, 1,500 win)"]
    CAL --> DEC["Scheme B Record Aggregation + COST Matrix -> accept / review"]
    G1 -->|"Coarse Routing Entropy H(g1, g2) / ln 2"| DEC
```

## Module-by-Module Tensor Dimensions, Parameters, and Gradient Flow

| Module | Status | Input Shape | Output Shape | Parameters | Gradient Flow (Train vs Inference) |
|---|---|---|---|---|---|
| `CAResNet stem + stage1 + stage2` | **Frozen** | `[B, 1, 4096]` | `[B, 48, 256]` | `18,820` | Always `requires_grad=False` (reuses `015` filters). |
| `CAResNet stage3` | **Frozen** (`A`) / **Trainable** (`B, C`) | `[B, 48, 256]` | `F [B, 192, 64]` | `121,638` | `027-A`: frozen (`feature_cache`). `027-B`: last `ResECABlock` or full `stage3` (`lr=1e-5`) on $G_2$. `027-C`: `stage3` (`lr=1e-5`) on all 20 files. |
| `W_head_2` (`AttnPool` / `GAP+GMP` / `RegFlatten` / `GAP`) | **New & Trainable** | `F [B, 192, 64]` | `z_W2 [B, 2]` | `770` – `49,154` | Trained strictly with **ground-truth** $G_2$ labels (`healthy=0, root_crack=1`), `lr=1e-4` (`5e-4` in `A`). |
| `fc_5` (Multi-task `027-C` only) | **Retained & Trainable** | `F [B, 192, 64]` | `z_5 [B, 5]` | `61,445` | Receives $\text{CE}_5$ gradients on all 20 source files (`train` only); unused at hierarchical inference. |
| `P_coarse` (`027-D1`) | **New & Source-Fit** | `u_p [N, 60]` | `[g2, g1] [N, 2]` | `61` | Convex LogisticRegression on all 20 source files (`Z=1` for `{1,2,4}`). |
| `P_tooth3` (`027-D1`) | **New & Source-Fit** | `u_p [N, 60]` | `q_tooth [N, 3]` | `183` | Convex balanced LogisticRegression exclusively on $G_1$ (`12` source files). |
| `HierarchicalFusion` (`Soft` / `Hard`) | **New (Non-Parametric)** | `[N,2], [N,3], [N,2]` | `p_hier [N, 5]` | `0` | Forward product / hard switch; no gradients (sequentially trained components). |
| `PostFusionScaler` | **Frozen-type (Fitted on `calib`)** | `p_hier [N, 5]` | `p_cal [N, 5]` | `1` ($T_{\text{post}}$) | Scalar NLL on `calib` (`1,500` win) only. |
| `AgentDecision027` | **Reuses `024/decision_024.py`** | `p_cal [300, 5]` | `Diagnosis027` | `calib` thresholds | Scheme B aggregation + `COST` matrix + `H(g1, g2)` coarse diagnostic. |

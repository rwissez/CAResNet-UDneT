# Branch 025 Architecture Diagram & Tensor Specifications

```mermaid
flowchart TD
    RAW["FROZEN INPUT: .MAT Signal (ch0, ch1, 48 kHz)"] --> WIN["Windowing 4096/2048 [B, 1, 4096] (per-window z-score)"]
    RAW --> PHYS["FROZEN: 60-dim 8-Rev Physics Features u_p = log1p(x_p) [N, 60]"]

    WIN --> STEM["FROZEN: CAResNet stem + stage1 (Conv5, ResECA) -> [B, 48, 1024]"]
    STEM --> ST2["FROZEN/TRAINABLE: stage2 -> [B, 48, 256] + NEW: Dropout1d(p=0.10)"]
    ST2 --> ST3["TRAINABLE: stage3 (2x Conv5 + 2x ResECA with NEW Dropout1d p=0.15) -> F [B, 192, 64]"]

    ST3 --> FLAT["Flatten [B, 12288] + NEW: Dropout(p=0.20) -> fc(12288->5) -> mu_W [B, 5]"]
    ST3 --> GAP["GAP [B, 192] -> NEW: ScaleHead (LayerNorm + Linear 192->5) -> logvar_W [B, 5]"]

    FLAT --> NEST["MC Nested Sampling (M=30 Dropout masks x S=16 Aleatoric logit draws)"]
    GAP --> NEST
    NEST --> PW_M["W MC Probabilities p_W^(m) [M, N, 5] + U_epi_W, U_alea_W"]

    PHYS --> PLAP["MODIFIED: Source Physics LR + Laplace Posterior N(theta_P, H_P^-1) -> p_P^(m) [M, N, 5]"]
    PHYS --> WBLAP["MODIFIED: Source WB LR + Laplace Posterior N(theta_wb, H_wb^-1) -> q_wb^(m) [M, N]"]
    PHYS --> PJIT["NEW: IQR Feature Jitter (S=16) -> U_alea_P [N]"]

    PW_M --> HIER["JOINT MC HIERARCHICAL PROPAGATION: Phi_E2b(p_W^(m), p_P^(m), q_wb^(m)) -> p_E2b^(m) [M, N, 5]"]
    PLAP --> HIER
    WBLAP --> HIER

    HIER --> PROP_U["Propagated Mean p_hier [N, 5], U_epi_hier, U_alea_hier, Coupling Var"]
    PW_M --> JS["Branch Disagreement D_JS(p_W, p_P)"]
    PLAP --> JS

    PROP_U --> UVEC["7-D Propagated Uncertainty Vector u(x) [N, 7]"]
    PJIT --> UVEC
    JS --> UVEC

    UVEC --> REF["NEW (025-C): Bounded Zero-Init Residual Refiner (gamma(u) * A_axes^T delta) -> p_ref [N, 5]"]
    PROP_U --> REF
    REF --> CAL["NEW: Post-Refinement Temperature Scaling T_post (calib only) -> p_cal^(m) [M, N, 5]"]

    CAL --> REC["Record Aggregation (Same MC draw m across 300 windows -> P_r^(m), U_epi_r, U_alea_r, E_accept)"]
    REC --> AGENT{"3-Way Record Agent Policy (calib thresholds + COST matrix)"}
    AGENT -->|"Low U_epi_r & U_alea_r, E_accept <= C_rev"| ACC["accept: Automatic Diagnosis"]
    AGENT -->|"High U_epi_W / WB boundary, P stable"| REA["physics_reassess: Order/WB Re-Audit"]
    AGENT -->|"High U_epi_P / U_alea_r or E_accept > C_rev"| REV["human_review: Engineer Escalation"]
```

## Module-by-Module Specification, Tensor Dimensions, and Gradient Flow

| Module | Status | Input Shape | Output Shape | Trainable Params & Scope | Gradient Flow (Train vs Inference) |
|---|---|---|---|---|---|
| `CAResNet stem + stage1 + stage2` | **Frozen** (`025-A1`) / **Trainable** (`025-A2`) | `[B, 1, 4096]` | `[B, 48, 256]` | `18,820` params | Frozen in `025-A1`; active in `025-A2`. `Dropout1d(0.10)` active in train **and** MC inference. |
| `CAResNet stage3` (`+ Dropout1d(0.15)`) | **Modified & Trainable** | `[B, 48, 256]` | `[B, 192, 64]` | `121,638` params | Gradients from MC-softmax NLL (`train` only). At inference, `Dropout1d(0.15)` active across $M=30$ passes; `ChannelNorm` eval. |
| `Mean Head` (`Dropout(0.20) + fc`) | **Modified & Trainable** | `[B, 192, 64]` | `mu_W [B, 5]` | `61,445` params | Gradients from MC-softmax NLL (`train` only). |
| `ScaleHead_W` (`LayerNorm + Linear`) | **New & Trainable** | `[B, 192, 64]` | `logvar_W [B, 5]` | `965` params | Gradients from MC-softmax NLL ($S=16$ latent logit samples, `train` only). |
| `PhysicsLaplace` (`P` & `WB`) | **Modified** (adds $H^{-1}$) | `[N, 60]` | `[M, N, 5]`, `[M, N]` | `305` (`P`), `61` (`WB`) | Convex fit on `train` + closed-form Hessian inversion; MC sampling at inference only. |
| `JointHierarchicalE2b` | **Frozen formula, MC-propagated** | `[M, N, 5]`, `[M, N]` | `p_E2b^(m) [M, N, 5]` | `0` params | Exact law-of-total-probability product per MC draw $m$; preserves $\text{Cov}(g_1, q_{\text{wb}})$. |
| `UncertaintyRefiner` (`025-C`) | **New & Trainable** | `ell [N,5], u [N,7]` | `p_ref [N, 5]` | `~350` params | Trained on `source_oof` only (upstream frozen); zero-init + L2 bounded $\gamma(u) \le 0.5$. |
| `PostRefinementScaler` | **New** | `p_ref [N, 5]` | `p_cal [M, N, 5]` | `1` scalar ($T_{\text{post}}$) | Fitted via NLL on `calib` (`1,500` win); applied identically across all $M$ MC draws. |
| `AgentDecision025` (`025-D`) | **Modified** | `[300, M, 5]` / record | `Diagnosis025` | `calib` thresholds | Aggregates within-draw $m$ first across 300 windows; routes 3-way operational action. |

# Branch 026 Architecture Specification

> **Exact Frozen Reference**: `024/E2b_factorized_wb` (`T_post = 2.1530`, `tau_ref = 0.46447`). Disabling all new `026` toggles (`alpha=0, eta=0, use_inv_wb=False, tau_wb=1, b_wb=0, beta=0, tau_post=tau_ref, reassess=False`) reproduces `024/E2b` to `< 1e-12`.

---

## 1. Complete System Architecture Diagram

```mermaid
flowchart TD
    X["Input Window x [B, 2, 4096] @ 48 kHz + speed_hz [B]"]

    subgraph FROZEN_W["FROZEN: Waveform Branch W (015 CAResNet)"]
        W_BB["CAResNet Backbone (Frozen, 192x64 -> Flatten 12288)"]
        W_HEAD["Linear 12288 -> 5 + Softmax -> p_W [B, 5]"]
        W_BB --> W_HEAD
    end

    subgraph PHYS_EXT["FROZEN Extractor + NEW 026-A1/A2 Physics Path"]
        P_EXT["012/physical.py (8 rev, 256 pts/rev) -> u_raw [B, 60]"]
        P_LOG["log1p -> u_p [B, 60]"]
        P_ENG["NEW 026-A1: Squared-RMS Energy Ratios -> v_wb [B, 30]"]
        P_ALIGN["NEW 026-A2/A3: Condition Aligner (Mean alpha, opt CORAL eta) -> u_p_tilde [B, 60]"]
        P_CLS["FROZEN P: StandardScaler + LogReg -> p_P [B, 5]"]
        P_SHIFT["Aligned Shift Proxy d_align [B] (from mu_1, Sigma_1)"]
        WB_CLS["NEW 026-A1: LoadInvariantWB (Train {1,4} only) -> q_wear [B]"]

        P_EXT --> P_LOG
        P_EXT --> P_ENG
        P_LOG --> P_ALIGN
        P_ALIGN --> P_CLS
        P_ALIGN --> P_SHIFT
        P_ENG --> WB_CLS
        P_ALIGN --> WB_CLS
    end

    subgraph FUSION_CAL["Factorized Fusion + NEW 026-B1 Hierarchical Conditional Calibration"]
        E2B["FROZEN E2b Factorization: g1, g2, r_W(0/3), p_P(2), g14 [B]"]
        B1_CAL["NEW 026-B1 (Calib I_14): q_tilde = sigmoid(tau_wb * logit(q_wear) + b_wb) [B]"]
        B1_OUT["Partition-Preserving p_hier [B, 5] (g14 & g2 exact)"]
        T_MOD["Scalar T_post [Calib all] + Optional Shift Mod T_eff(d_align, beta) on clamped log p_hier -> p_cal [B, 5]"]
        B2_CTRL["ABLATION CONTROL 026-B2: Global 5-Class Quadratic Reg-BCTS (Never stacked with B1)"]

        E2B --> B1_OUT
        B1_CAL --> B1_OUT
        B1_OUT --> T_MOD
        E2B -. "Control branch only" .-> B2_CTRL
    end

    subgraph RECORD_DECISION["Record Aggregation & Priority Decision (026-C, Inference Only)"]
        AGG["Record Aggregation: Scheme A (Mean) vs Scheme B (1 - H/ln5) -> P_r [5], d_r"]
        PRIO1{"Priority 1: d_r > tau_shift?"}
        PRIO2{"Priority 2: E_accept <= 1.5 AND c_r >= tau_conf AND y_r != wear?"}
        PRIO3{"Priority 3: Top-2 == {broken, wear}?"}
        RE16["NEW Operational 16-Rev Path: Stitch contiguous windows -> physical.py(REVOLUTIONS=16, 0.0625X) -> P_r^(16)"]
        RE_CHK{"Margin >= 0.15 AND E_accept^(16) <= 1.5?"}
        ACT_ACC["ACCEPT"]
        ACT_RE["ACCEPT AFTER 16-REV REASSESSMENT"]
        ACT_HUM["HUMAN REVIEW"]

        AGG --> PRIO1
        PRIO1 -- "Yes (Preempts all)" --> ACT_HUM
        PRIO1 -- "No" --> PRIO2
        PRIO2 -- "Yes" --> ACT_ACC
        PRIO2 -- "No" --> PRIO3
        PRIO3 -- "Yes" --> RE16
        PRIO3 -- "No" --> ACT_HUM
        RE16 --> RE_CHK
        RE_CHK -- "Yes" --> ACT_RE
        RE_CHK -- "No" --> ACT_HUM
    end

    X --> W_BB
    X --> P_EXT
    W_HEAD --> E2B
    P_CLS --> E2B
    WB_CLS --> B1_CAL
    P_SHIFT --> T_MOD
    T_MOD --> AGG
    P_SHIFT --> AGG
```

---

## 2. Module-by-Module Tensor Dimensions, Parameters, and Fitting Flow

### 2.1 Feature Extraction & Alignment Modules
| Component | Status | Input Shape | Output Shape | Mathematical Operation | Trainable / Fitted Params | Data Split Used to Fit |
|---|---|---|---|---|---|---|
| `W` (CAResNet + Head) | **Frozen** | `[B, 2, 4096]` | `F_W: [B, 192, 64]`, `p_W: [B, 5]` | 1D ResNet + Channel Attn + Linear `12288->5` | `0` updated | Pretrained `015` (Train cond 1) |
| `012/physical.py` | **Frozen** | `[B, 2, 4096]`, `speed [B]` | `u_raw: [B, 60]` | `8`-rev angle resampling (`256/rev`), `3` bands (`400-1300`, `1300-3700`, `3700-6300`), `3.125X` & `0.21875X` | `0` (analytic DSP) | None |
| `SpectralEnergyExtractor` (`026-A1`) | **New** | `u_raw: [B, 60]` | `v_wb: [B, 30]` | Squared-RMS band energy ratios $r^{\text{eng}}_{c,b}$, harmonic/sideband energy ratios $f^{\text{eng}}, s^{\text{eng}}$, log broadband ratios, crest/kurtosis | `0` (analytic transform, $\epsilon_e=10^{-12}$) | None |
| `MeanAligner` (`026-A2`, Primary) | **New** | `u_p = log1p(u_raw): [B, 60]` | `u_p_tilde: [B, 60]`, `d_align: [B]` | $\tilde{u}_p = u_p - \alpha(\hat{\mu}_2 - \mu_1)$; Mahalanobis $\tilde{d}_{\text{align}}$ under $\Sigma_1^{-1}$ | `mu_1 [60]`, `Sigma_1 [60,60]` (Train); `mu_2_hat [60]` (Calib unlabeled); `alpha [1]` | `mu_1, Sigma_1`: Train; `mu_2_hat`: Unlabeled Calib; `alpha`: Source 4-speed LOSO |
| `CoralAligner` (`026-A3`, Ablation) | **New** | `u_p: [B, 60]` | `u_p_tilde: [B, 60]` | $(1-\eta)I_{60} + \eta\Sigma_1^{1/2}\hat{\Sigma}_2^{-1/2}$ | Adds `Sigma_2_hat [60,60]` (Ledoit-Wolf), `eta [1]` | `Sigma_2_hat`: Unlabeled Calib; `eta`: Source LOSO |
| `P` (Source Physics Cls) | **Frozen** | `u_p_tilde: [B, 60]` | `p_P: [B, 5]` | Frozen `StandardScaler` + Multinomial `LogReg(C=0.1)` | `0` updated | Frozen from `024` (Train cond 1) |
| `LoadInvariantWB` (`026-A1`) | **New** | `cat(v_wb, u_p_tilde)` (`[B, 90]`) or `v_wb` (`[B, 30]`) | `q_wear: [B]` | `StandardScaler` + L2 Binary `LogisticRegression` (L-BFGS exact convex optimum) | `91` (or `31`) scalar weights | **Labeled Train `{1, 4}` only** (`~2400` windows, `8` files); `C` via Source LOSO |

**Detailed `v_wb` (`30`-dim) Coordinate Layout**:
- `0..5` (`6` dims): $r^{\text{eng}}_{c,b} = \text{RMS}_{c,b}^2 / (\sum_{k=1}^3 \text{RMS}_{c,k}^2 + \epsilon_e)$ for $c \in \{0,1\}, b \in \{1,2,3\}$.
- `6..11` (`6` dims): $\log\big((\text{RMS}_{c,b}^2 + \epsilon_e) / (\text{rms}_c^2 + \epsilon_e)\big)$ for $c \in \{0,1\}, b \in \{1,2,3\}$.
- `12..14` (`3` dims): Cross-channel band energy log-balance $\log\big((\text{RMS}_{0,b}^2 + \epsilon_e) / (\text{RMS}_{1,b}^2 + \epsilon_e)\big)$ for $b \in \{1,2,3\}$.
- `15..20` (`6` dims): Energy-normalized cumulative fault-harmonic concentration $\sum_{h=1}^4 f^{\text{eng}}_{c,b,h}$ for $c \in \{0,1\}, b \in \{1,2,3\}$.
- `21..25` (`5` dims): Channel-averaged energy-normalized harmonic profile $\frac{1}{2}\sum_c \frac{1}{3}\sum_b f^{\text{eng}}_{c,b,h}$ ($h=1..4$) + total sideband-to-harmonic energy ratio.
- `26..29` (`4` dims): Scale-free waveform shape statistics `[ch0_crest, ch1_crest, ch0_kurtosis, ch1_kurtosis]`.

### 2.2 Hierarchical Factorization & Calibration Modules
| Component | Status | Input Shape | Output Shape | Mathematical Operation | Trainable Params | Fitting Split & Method |
|---|---|---|---|---|---|---|
| `E2b` Factorizer | **Frozen Eq.** | `p_W [B,5], p_P [B,5], q_wear [B]` | `p_e2b [B,5], g1 [B], g2 [B], g14 [B]` | `024` exact hierarchical partition | `0` | Analytic |
| `HierarchicalWBCalibrator` (`026-B1`, Primary) | **New** | `q_wear [B], g1, g2, r_W, p_P(2)` | `p_hier [B, 5]`, `p_cal [B, 5]` | $\tilde{q} = \sigma(\tau_{\text{wb}}\ell_{\text{wb}} + b_{\text{wb}})$ inside $G_{14}$, then scalar $T_{\text{post}}$ | **3**: $(\tau_{\text{wb}}, b_{\text{wb}}, T_{\text{post}})$ | $(\tau_{\text{wb}}, b_{\text{wb}})$ on `calib` $\mathcal{I}_{14}$ (`L-BFGS-B`); $T_{\text{post}}$ on all `calib` (`SLSQP/L-BFGS-B`) |
| `QuadraticRegBCTS` (`026-B2`, Control) | **New (Control)** | `p_e2b [B, 5]` | `p_bcts [B, 5]` | $\text{softmax}(\tau\log(p_{\text{e2b}}+\epsilon) + b)$ with $\mathbf{1}^\top b = 0, \tau \in [0.1,4.0]$ | **6** (`5` free): $(\tau, b_0..b_4)$ | All `calib` (`1500` win) via `SLSQP` + quadratic penalty around $\tau_{\text{ref}}$ |
| `ShiftModTemp` (`026-C1`, Ablation) | **New** | `p_hier [B, 5], d_align [B]` | `p_cal [B, 5]` | $\text{softmax}\big(\log(p_{\text{hier}}+\epsilon)/T_{\text{eff}}(d_{\text{align}})\big)$ | **1**: $\beta \ge 0$ (`beta=0` control vs `beta>0`) | Source LOSO + `calib` sensitivity check |

### 2.3 Inference-Only Record & Decision Modules (`026-C`)
| Component | Status | Input Shape | Output Shape | Operation & Threshold Source |
|---|---|---|---|---|
| `RecordAggregator` | **Modified** | `p_cal [N_r, 5]`, `d_align [N_r]` (`N_r=300`) | `P_r [5], d_r scalar` | Compares `Scheme A` (`mean`) vs `Scheme B` (`1 - H/ln5` weighted mean) selected on Source LOSO |
| `Reassess16Rev` (`026-C3`) | **New** | Stitched raw record windows `[K*2048+2048, 2]` + `speed_hz` | `P_r^(16) [5], q_wear^(16)` | Calls `012/physical.py` with `REVOLUTIONS=16` (`0.0625X`), aligns with `MeanAligner`, runs `LoadInvariantWB` + `026-B1` |
| `StrictPriorityAgent` | **New** | `P_r [5], d_r, P_r^(16) [5]` | Action $\in$ `{accept, accept_after_reassess, human_review}` | Priority 1: `d_r > tau_shift` $\to$ `human_review`; Priority 2: `E_accept <= 1.5 & c_r >= tau_conf & pred != wear` $\to$ `accept`; Priority 3: top-2 $\in \{1,4\}$ $\to$ `Reassess16Rev`; Priority 4: `human_review` |

---

## 3. Gradient & Optimization Flow Separation
Because `W` and `P` are frozen (`requires_grad=False`) and the logistic classifiers (`LoadInvariantWB`, `HierarchicalWBCalibrator`, `QuadraticRegBCTS`) are solved as **globally convex problems via closed-form Hessians / `L-BFGS-B` / `SLSQP`**, there is **zero neural backpropagation through `W` or `E2b`**, zero gradient leakage from `test`/`test_ood`, and zero stochastic non-determinism across seeds (`random_state=0` gives bit-reproducible solutions).

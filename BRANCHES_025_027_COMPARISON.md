# Comparative Analysis: Frozen `024/E2b` vs Branches `025`, `026`, and `027`

> **Purpose**: Side-by-side comparison of the three independent research branches anchored on frozen `024/E2b_factorized_wb`, clarifying their distinct hypotheses, bottlenecks targeted, architectural assumptions, risks, and contributions to a trustworthy wind turbine gearbox diagnosis agent.

---

## 1. Side-by-Side Research Matrix

| Dimension | Frozen Baseline `024/E2b` | Branch `025` (Uncertainty-Guided Fusion) | Branch `026` (Gemini Independent Proposal) | Branch `027` (Specialized Hierarchical Heads) |
|---|---|---|---|---|
| **Status** | **Frozen & Verified** (`10/10` OOD files, `88.53%` win acc) | **Design Ready** (`025/DESIGN.md`) | **Blocked on Missing Input** (`026/GEMINI_ORDER_PROMPT.md`) | **Design Ready** (`027/DESIGN.md`) |
| **Core Hypothesis** | Partition-consistent law-of-total-probability factorization + continuous `WB` + post-fusion $T_{\text{post}}$ eliminates `healthy -> broken` leakage | Explicit classification epistemic ($U_{\text{epi}}$) & aleatoric ($U_{\text{alea}}$) uncertainty can refine `E2b` log-odds and drive a 3-way (`accept` / `physics_reassess` / `human_review`) Agent | `[PENDING: Awaiting Gemini's original hypothesis]` (must be independent of `025` & `027`) | Task-specialized training objectives & heads (`P_coarse`, `P_tooth3`, `W_head_2`) produce better-separated representations than post-hoc probability restriction of 5-class models |
| **Primary Bottleneck Targeted** | Fixed `P_fault3` leakage & `023` in-sample `tau` leak | Remaining `wear`/`healthy` boundary errors, calibration (`ECE 0.0959`), and coarse 2-way `review` workload (`60%` coverage under `policy_cost_conf`) | Remaining `wear` recall (`47.33%` test / `60.67%` OOD), `healthy` `E_accept` review penalty, or cross-speed calibration shift (per Gemini's choice) | Gradient conflict inside 5-class `W` (`fc_5`) and 5-class `P` hyperplanes forced to learn cross-group distinctions (`H` vs `R` in `P`; `W` in `W`) |
| **Backbone Modification** | None (frozen `015` `CAResNet` + frozen 5-class `P` + source-OOF `WB`) | Adds `seed 1, 2` 4096-pt `CAResNet` for Deep Ensemble + `ScaleHead_W` (`192->5`) on frozen feature maps; backbone `seed 0` preserved | `[PENDING]` (must use canonical `4096/2048` 12,000-window protocol) | Replaces/augments heads with `W_head_2` (`192->2` or `12288->2`), `P_coarse` (`60->2`), `P_tooth3` (`60->3`); `027-B/C` fine-tune `stage3` |
| **Uncertainty Mechanism** | Post-fusion $T_{\text{post}}$, record entropy $H_r$, $c_r$, `d_shift`, `d_phys`, `COST` matrix | 4-way split: $U_{\text{epi}, W}$ (3-seed MI), $U_{\text{epi}, P}$ (20-bootstrap MI), $U_{\text{alea}, W}$ (`ScaleHead` MC), $U_{\text{alea}, P}$ (IQR jitter); rejects `UEM1d` recon variance | `[PENDING]` | Coarse group entropy $H(g_1, g_2)/\ln 2$, specialized within-group margins, post-fusion $T_{\text{post}}$, coarse-error audit |
| **Operational Agent Impact** | 2-way (`accept` / `review`); `policy_maxp_rule` `80%` cov @ `0%` risk; `policy_cost_conf` `60%` cov | 3-way (`accept` / `physics_reassess` / `human_review`): routes `W`-shift cases to automated physics re-audit instead of immediate human escalation | `[PENDING]` | Better-calibrated specialized probabilities may reduce `E_accept` on `healthy` (`N2_30/35`) and raise `wear` recall without harming `broken` |
| **Dominant Risk / Failure Mode** | `wear` recall (`47.3%` test / `60.7%` OOD); `N2_30/35` flagged for review by `COST[broken,healthy]=10` | `E2b` is already `97.57%` on source OOF, so learned residual refiner may overfit or collapse $\gamma \to 0$; 3-seed ensemble triples `W` training cost | `[PENDING]` | `W_head_2` trained only on 8 Group 2 files (`027-A/B`) can overfit or produce uncalibrated OOD outputs on misrouted Group 1 samples |
| **Built-In Safeguard** | `E1` nested-OOF confirmed `tau=None` fallback | Compare learned refiner vs zero-parameter analytical precision weighting; strict source-OOF hyperparameter selection; `<=` kill gate vs `E2b` | Pre-registered `026/EXPERIMENT_PLAN.md` & `026/IMPLEMENTATION_PLAN.md` | Compare GAP vs reg. Flatten & `027-C` MTL on source OOF; soft fusion primary + `027-D0` control + coarse-error propagation table |

---

## 2. How the Branches Relate to the Overall Research Objectives

The overarching research goal is a **trustworthy wind turbine gearbox diagnosis agent**, evaluated along three orthogonal axes:
1. **Physics-Informed Representation & Specialization (`027`)**: Tests *where* cross-condition discriminability is gained — whether training specialized heads (`P_coarse`, `P_tooth3`, `W_head_2`) genuinely beats restricting general 5-class heads (`024/E2`, `024/E2b`).
2. **Uncertainty Decomposition & Risk-Aware Decision-Making (`025`)**: Tests *how* decomposed epistemic vs aleatoric uncertainty improves calibration, error/OOD awareness, and 3-way operational triage (`accept` / `physics_reassess` / `human_review`) on top of `024/E2b`.
3. **Independent Alternative Hypothesis (`026`)**: Preserves an uncontaminated slot for Gemini's independent proposal once supplied via [`026/GEMINI_ORDER_PROMPT.md`](026/GEMINI_ORDER_PROMPT.md).

---

## 3. Recommended Review & Execution Sequence

1. **Review & Approve Designs Independently**:
   - Inspect [`025/DESIGN.md`](025/DESIGN.md) and [`027/DESIGN.md`](027/DESIGN.md).
   - Copy [`026/GEMINI_ORDER_PROMPT.md`](026/GEMINI_ORDER_PROMPT.md) to Gemini and paste its output back to complete [`026/DESIGN.md`](026/DESIGN.md).
2. **Execute Each Branch in Isolation**:
   - Run `025`, `026`, and `027` separately against the identical `12,000`-window (`40` files × `300` windows) protocol, each writing only to its own `<branch>/outputs/run_300win/` directory.
3. **Post-Evaluation Synthesis (Only After Independent Benchmarks)**:
   - Only after each branch proves individual gains against its kill criteria vs frozen `024/E2b`, decide whether the winning specialized architecture (`027`) and the winning uncertainty/3-way Agent policy (`025` or `026`) should be combined into a final unified system.

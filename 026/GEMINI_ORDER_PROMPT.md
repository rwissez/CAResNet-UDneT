# Gemini Independent Research Order (`026`) — Ready-to-Copy Prompt

Copy the entire fenced prompt below and paste it to Gemini. Once Gemini replies, paste its response back into this session so we can expand it verbatim into Branch `026` without altering its core hypothesis.

---

```markdown
# Role & Context: Wind Turbine Gearbox Trustworthy Diagnosis (Branch 026)

You are designing **Branch 026**, an independent research proposal built on top of our frozen **Experiment 024 (`E2b_factorized_wb`)** baseline for wind turbine planetary gearbox fault diagnosis (WT-Planetary dataset: 5 classes — `0: healthy`, `1: broken`, `2: missing_tooth`, `3: root_crack`, `4: wear`).

## 1. Overall Research Objective
The goal is **not** solely to maximize fault classification accuracy, but to build a **trustworthy operational diagnosis agent** that integrates:
- Reliable cross-condition fault classification under load & speed shift,
- Calibrated probability estimation & error/shift detection, and
- Risk-aware operational decision-making (`accept` vs `review` under asymmetric maintenance costs).

## 2. Frozen Reference Baseline (`024/E2b_factorized_wb`, Do Not Modify)
- **Canonical Protocol**: 40 original `.MAT` files × 300 windows/file = **12,000 SHA-256-verified windows** (`length=4096`, `stride=2048`, `per_window_std`, `fs=48 kHz`):
  - `train` (`source_oof`): Condition 1 @ 20/25/30/35 Hz — 20 files (6,000 windows)
  - `calib`: Condition 2 @ 20 Hz — 5 files (1,500 windows; scalar temperature & threshold selection ONLY)
  - `test`: Condition 2 @ 25 Hz — 5 files (1,500 windows)
  - `test_ood`: Condition 2 @ 30/35 Hz — 10 files (3,000 windows; exploratory — previously inspected)
- **Backbones**:
  - `W`: 4096-pt 1D `CAResNet` (`ch0`, feature map `[B, 192, 64]`, `Flatten -> 12288 -> 5`) trained on Condition 1. Standalone `test = 64.87%` (`3/5`), `test_ood = 55.97%` (`5/10`), `wear_recall = 0.0%`, `healthy_recall = 54.0%`, `broken_harm = 423`.
  - `P`: 60-dim 8-revolution envelope-order physics features (`ch0`/`ch1`, bands `400-1300`, `1300-3700`, `3700-6300` Hz, fault order `3.125`, carrier `0.21875`, 1–4 harmonics + sidebands, `StandardScaler + LogisticRegression`). Standalone `test = 67.00%` (`3/5`), `test_ood = 70.83%` (`7/10`), `healthy_recall = 1.67%`, `wear_recall = 56.67%`.
- **Frozen `024/E2b_factorized_wb` Formulation & Results**:
  - Partition-consistent factorization (`G_tooth = {1,2,4}` from `P`, `G_nontooth = {0,3}` total mass from `P` split conditionally by `W`, `{1,4}` split continuously by source-OOF `wear_vs_broken` probability `q_wear`), followed by post-fusion scalar temperature scaling `T_post = 2.1530` on `calib`.
  - **`test`**: Window `87.27%`, Macro-F1 `0.8658`, File `4/5`, `healthy 95.0%`, `wear 47.33%` (`100%` prec), `ECE 0.0921`, `NLL 0.3523`.
  - **`test_ood`**: Window `88.53%`, Macro-F1 `0.8828`, File **`10/10`**, `healthy 85.5%`, `broken 96.83%`, `missing_tooth 100%`, `root_crack 99.67%`, `wear 60.67%` (`100%` prec), `broken_harm = 19`, `ECE 0.0959`, `NLL 0.3556`.
  - **Record-Level Agent (`024/decision_024.py`)**: OOD record acc `10/10`, post-hoc AURC `0.0000`; `policy_maxp_rule` achieves `80%` coverage (`8/10`) at `0%` selective risk (`policy_cost = 0.30` vs `1.50` always-review); `policy_cost_conf` accepts `60%` (`6/10`) because both `healthy` OOD records (`c_r ≈ 0.78`) exceed `C_REVIEW = 1.5` (`E_accept ≈ 2.0` under `COST[broken, healthy] = 10`).

## 3. Remaining Bottlenecks You May Address
1. `wear` window recall under load shift (`47.33%` on `test` 25 Hz; `60.67%` on `test_ood` 30/35 Hz — remaining `wear` windows leak into `broken`/`root_crack`), causing `W2_25.MAT` (`test`) to fail at the file level (`4/5`).
2. `healthy` OOD recall (`85.5%`) and `E_accept ≈ 2.0 > 1.5` on `N2_30`/`N2_35`, forcing `policy_cost_conf` to flag healthy turbines for review (`60%` coverage).
3. Calibration & selective risk under `calib` (`n=5` records, 20 Hz) vs higher speeds (`25/30/35` Hz).
4. **Independence Constraint**: Do **NOT** propose (a) uncertainty-guided residual log-probability refinement + 3-way ensemble/ScaleHead gating (Branch `025`), or (b) retraining `CAResNet` with a specialized `{healthy, root_crack}` binary head `W_head_2` + specialized 3-class/2-class physics heads (Branch `027`). Propose a genuinely distinct research direction!

## 4. Required Output Format (Answer All 7 Sections Concrete & Mathematically)
1. **Underlying Research Hypothesis**: One falsifiable primary hypothesis + sub-hypotheses.
2. **Technical Bottleneck Addressed**: Exact failure mode in `024/E2b` (windows, files, classes, or decision layer) and why `024/E2b` misses it.
3. **Proposed Architecture & Mathematical Formulation**: Exact inputs, feature/model/domain-alignment/calibration equations, and how it interfaces with `024/E2b` or replaces part of it without touching `test`/`test_ood` labels.
4. **Required Code Modifications**: Exact new modules under `026/`, tensor shapes, and read-only reuse of `015`/`024` artifacts.
5. **Training & Evaluation Strategy**: Source 4-speed OOF validation, `calib`-only threshold/temperature fitting, sub-experiments (`026-A`, `026-B`, ...), and acceptance/kill criteria vs `024/E2b`.
6. **Potential Failure Modes & Limitations**: What could go wrong (e.g., overfitting 20 source files, speed-confounding, calibration drift) and how it will be detected.
7. **Expected Contributions to Overall Research Objectives**: Impact on classification, calibration, error detection, selective risk, and operational decision cost.
```

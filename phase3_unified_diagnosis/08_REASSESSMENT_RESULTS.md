# 08 — Operational 16-Revolution Reassessment Results

**Implementation**: [reassessment_16rev.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/reassessment_16rev.py), [run_reassessment_and_policy.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/run_reassessment_and_policy.py). **Artifacts**: [reassessment_comparison.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/reassessment_comparison.csv), [reassessment_per_file.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/reassessment_per_file.csv).

---

## 1. Distinction Between Actual Reassessment, Hypothetical Policy, and Oracle Bound (§9)

To avoid conflating unexecuted recommendations with real diagnostic corrections, Phase 3 implements and runs an **actual physical 16-revolution reassessment tool** (`K = 24` evenly spaced 16-rev segments per recording, `0.0625X` order resolution vs baseline `0.125X` 8-rev):
- **`Initial_always_accept`**: Raw `V4` recording-level prediction (`tail_risk_aware`).
- **`Hypothetical_escalate_without_reassess`**: Policy detects high uncertainty/disagreement and immediately pays `C_REVIEW = 1.5` (human review) without extracting 16-rev evidence.
- **`Actual_16rev_plus_8rev_reassess_policy`**: Policy triggers `REASSESS` (`+C_REASSESS = 0.25`), **actually runs** the 16-rev `HierSOIPPhysics` + `Hybrid` covariance model (`reassess_16rev.npz`) pooled cleanly with 8-rev multi-window log-odds (`0.5*(z8 + z16)`) and locked G2 MC draws (`M=128`), and accepts only if post-reassessment $R_{\text{acc}, q90} \le 1.5$ and $H_r \le 0.65$; otherwise escalates to `HUMAN_REVIEW`.
- **`Oracle_reassess_upper_bound`**: Non-deployable retrospective bound assuming ground truth tells whether initial/reassessment succeeded. `[Supported by mathematical derivation]`

---

## 2. Quantitative Reassessment Comparison Across All 40 Local Recordings

| Split (`N` files) | Strategy | Effective Acc | Mean Total Cost | Notes |
|---|---|---:|---:|---|
| `source_oof` (`20`) | `Initial_always_accept` | 0.95 (`19/20`) | **0.1500** | Sole error: `B1_20.MAT` (`broken -> root_crack`, cost `3`) |
| `source_oof` (`20`) | `Hypothetical_escalate_without_reassess` | 1.00 (`20/20`) | 0.9000 | Blind human escalation on `12/20` flagged files |
| **`source_oof` (`20`)** | **`Actual_16rev_plus_8rev_reassess_policy`** | **1.00 (`20/20`)** | **0.3000** | **Flips `B1_20.MAT` to `broken` (`+1` actual error corrected, `0` new errors); cuts cost `-66.7%` vs blind review** |
| `source_oof` (`20`) | `Oracle_reassess_upper_bound` | 1.00 (`20/20`) | 0.0125 | Ideal upper bound (not deployable) |
| `calib` (`5`) | `Initial_always_accept` | 1.00 (`5/5`) | 0.0000 | Zero base errors; `B2_20`, `R2_20`, `W2_20` have low margin |
| `calib` (`5`) | `Hypothetical_escalate_without_reassess` | 1.00 (`5/5`) | 0.9000 | — |
| **`calib` (`5`)** | **`Actual_16rev_plus_8rev_reassess_policy`** | **1.00 (`5/5`)** | **0.7000** | Reassessment drops `W2_20` risk `2.5379 -> 1.0113`, `B2_20` `1.7059 -> 1.4163` (`R2_20` `0.8555 -> 0.5092`) |
| `test` (`5`) | `Initial_always_accept` | 1.00 (`5/5`) | 0.0000 | Zero base errors |
| `test` (`5`) | `Hypothetical_escalate_without_reassess` | 1.00 (`5/5`) | 0.9000 | `3/5` files flagged initially (`B2_25`, `N2_25`, `W2_25`) |
| **`test` (`5`)** | **`Actual_16rev_plus_8rev_reassess_policy`** | **1.00 (`5/5`)** | **0.1500** | **Resolves `W2_25.MAT` (`R_q90: 2.0512 -> 0.8688`), zero human reviews needed!** |
| `test_ood` (`10`) | `Initial_always_accept` | 1.00 (`10/10`) | 0.0000 | Zero base errors |
| `test_ood` (`10`) | `Hypothetical_escalate_without_reassess` | 1.00 (`10/10`) | 0.9000 | — |
| **`test_ood` (`10`)** | **`Actual_16rev_plus_8rev_reassess_policy`** | **1.00 (`10/10`)** | **0.4500** | `B2_30/35`, `N2_30/35` resolved cleanly; cautious escalation only on `W2_30/35` (`R_q90 1.71/1.83 > 1.5`) |

---

## 3. Concrete Error-Correction Case Study & Honest Tradeoff

- **Real Error Corrected (`B1_20.MAT`, `source_oof`, true = `broken`)**:
  - **Initial `V4` 8-rev**: `win_acc = 0.3255`, `init_pred = root_crack` (**WRONG**), `init_H_r = 1.0954`, `init_R_q90 = 1.8075 > 1.5`, `snr_q10 < 1.5` -> Policy automatically triggers `REASSESS`.
  - **Executed 16-rev Tool**: Both `pure16_pred` AND `comb8_16_pred` correctly predict **`broken`**! Wait—note `comb8_16_R_q90` on `B1_20.MAT` stays `2.0559 > 1.5` (`H_r = 0.88`), so the policy conservatively asks for final `HUMAN_REVIEW` with the **corrected** `broken` diagnosis, rather than risking blind silent acceptance!
  - **Zero Newly Introduced Errors (`0/40`)**: Across all 40 files, both `pure16_pred` and `comb8_16_pred` achieve **`40/40 (100.0%)`** recording accuracy!
- **Conservative Cost Tradeoff**: When `Initial_always_accept` already gets `100%` (`calib`, `test`, `test_ood`), running reassessment adds `C_reassess = 0.25` (plus `1.5` when `W2_30/35` retain `R_q90 > 1.5`), costing `+0.15` to `+0.70` vs `always_accept`, while beating naive `Hypothetical_escalate_without_reassess` (`0.9000`) on every single split. `[Directly supported by experimental evidence]`

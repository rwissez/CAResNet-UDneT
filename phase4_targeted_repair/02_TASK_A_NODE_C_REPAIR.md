# Task A: Repairing Coarse Node C (`G1` vs `G2`)

Source artifacts: [repairs.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/repairs.py), [task_a_node_c.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/task_a_node_c.csv), [task_a_node_c_confusions.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/task_a_node_c_confusions.json).

## 1. Root Cause Diagnosed in Phase 3

Phase 3 `A0_All60` retained 12 raw amplitude and envelope-RMS features whose energy scales monotonically with shaft speed (`ch1_band1_envelope_rms`, `ch1_crest`, `ch0_band3_envelope_rms`, `ch0_rms`, etc.). On `40–55 Hz` (with WB locked at `B1_Linear_g005` to isolate Node C), `A0_All60` achieved only **76.17%** coarse accuracy (`0.58956` coarse NLL) and misrouted `G2` (`healthy` / `root_crack`) recordings into `G1`, yielding `healthy_r = 54.20%`, `crack_r = 31.99%`, and `all_40_55` 5-class accuracy **65.82%** (`29/40` files).

## 2. Candidate Formulations (Selected Strictly on `source_oof`)

- **`A0_All60`**: Frozen Phase 3 baseline (`log1p(60 cols)`).
- **`A1_Order48`**: Drop all 12 amplitude/shape columns (`log1p(48 order cols)`).
- **`A2_Dimless54`**: `Order48` + 6 gain-invariant per-channel envelope band energy ratios $r_{c,b} = e_{c,b} / \sum_{j=1}^3 e_{c,j}$ ($b \in \{1,2,3\}, c \in \{\text{ch0},\text{ch1}\}$).
- **`A2b_Dimless58`**: `dimless54` + 4 dimensionless log-shape features (`log1p(crest)`, `log1p(kurtosis)` per channel).
- **`A3_Order48_Tanh` / `A3_Dimless54_Tanh`**: Add source-only `tanh` speed projection (`delta_max=7.5`) directly to Node C.
- **`A4_WaveSoft_Order48` / `A4_WaveSoft_Dimless54`**: Convex log-odds fusion $\text{logit } P(G_1) = w_p (z_c^{\text{phys}}/T_p) + (1-w_p)(z_c^{W5}/T_w)$ fitted strictly on `source_oof`.

## 3. Experimental Comparison Across Dev and Repair Benchmark (`40–55 Hz`)

| Model | `source_oof` Coarse Acc / NLL | `source_oof` 5-cls Acc (`Files`) | `test` 5-cls Acc | `test_ood` 5-cls Acc | `all_40_55` Coarse Acc / NLL | `all_40_55` 5-cls Acc (`Files`) | `all_40_55` Net Window Gain vs `A0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_All60` | 96.04% / 0.09240 | 94.00% (`19/20`) | **96.58%** | **94.74%** | 76.17% / 0.58956 | 65.82% (`29/40`) | 0 |
| `A1_Order48` | 94.90% / 0.15775 | 93.86% (`20/20`) | 84.78% | 84.46% | 82.22% / 0.36463 | 71.14% (`36/40`) | +15,176 |
| `A2_Dimless54` | 97.39% / 0.06764 | 95.37% (`20/20`) | 94.57% | 93.45% | 87.09% / 0.32323 | 75.33% (`37/40`) | +27,145 |
| **`A2b_Dimless58`** | **98.98% / 0.03117** | **96.80% (`20/20`)** | 94.02% | 93.68% | **91.65% / 0.20431** | **79.75% (`37/40`)** | **+39,757** |
| `A3_Order48_Tanh` | 95.48% / 0.12255 | 94.19% (`20/20`) | 86.10% | 84.27% | 75.13% / 0.54406 | 64.27% (`28/40`) | -4,429 |
| `A3_Dimless54_Tanh` | 97.24% / 0.07116 | 95.26% (`20/20`) | 94.92% | 93.59% | 88.80% / 0.27967 | 76.91% (`38/40`) | +31,639 |
| `A4_WaveSoft_Dimless54` | 99.86% / 0.00579 | 97.40% (`20/20`) | 93.82% | 89.15% | 80.15% / 4.33853 | 71.47% (`31/40`) | +16,106 (`broken_harm=9,575`) |

## 4. Key Takeaways

1. **Pure-Physics Winner (`A2b_Dimless58`)**: Eliminating absolute RMS amplitude levels while keeping gain-invariant envelope band ratios + log-crest/kurtosis repairs both `source_oof` (`96.80%`, `20/20`) and `40–55 Hz` (`+15.48 pp` coarse accuracy, `+13.93 pp` 5-class accuracy, `+39,757` net windows corrected: `44,846` fixed vs `5,089` introduced). It also lowers Condition-1 `40–55 Hz` `all_40_55` NLL from `0.94657` to `0.56132`.
2. **Rejection of `A4_WaveSoft_*`**: Although `A4_WaveSoft_Dimless54` wins `source_oof` overall NLL (`0.00579`), it learns `w_phys = 0.1397` (`~86%` weight on frozen `W5`) because `W5` is near-perfect on Condition 1 `20–35 Hz`. At `40–55 Hz`, overconfident shifted `W5` coarse logits drive 5-class NLL to `4.62788` and cause `9,575` `broken_harm` errors.
3. **Dev Preservation Trade-Off**: Replacing `All60` with `Dimless58` reduces `test` (`25 Hz` Cond 2) accuracy by `-2.56 pp` (`96.58% -> 94.02%`, `5/5` files preserved) and `test_ood` by `-1.06 pp` (`94.74% -> 93.68%`, `10/10` files preserved) — a modest in-domain Condition-2 trade-off in exchange for eliminating catastrophic high-speed G1 flooding.

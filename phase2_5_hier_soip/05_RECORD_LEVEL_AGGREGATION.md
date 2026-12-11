# 05 — Recording-Level Diagnosis, 7-Method Aggregation, and Cluster Bootstrap

**Implementation**: [record_aggregation.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/record_aggregation.py). **Results**: [e3_record_aggregation.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_record_aggregation.csv).

---

## 1. Why Recording-Level Evaluation Must Be Central (§6)

Under `all_valid`, the dataset comprises **`287,712` sliding windows (`4096` samples each) extracted from only `40` physical `.MAT` recordings** (`20` `source_oof`, `5` `calib`, `5` `test`, `10` `test_ood`). Treating overlapping windows as i.i.d. observations creates catastrophic inference errors:
1. Naive window-level binomial confidence intervals overstate effective sample size by `~7,190x`, making practically identical architectures look statistically significant (`+/- 0.2%` vs true cluster CI widths of `+/- 7% to 20%`). `[Supported by mathematical derivation]`
2. Maintenance engineers act on an entire inspection event (recording $r$), not an isolated `~0.1–0.2 s` window.
3. Naive linear opinion pooling $\bar{P}_r = \frac{1}{N_r}\sum_{i=1}^{N_r} P_i$ averages probabilities over correlated overlapping windows, which blurs genuine epistemic confidence ($H_r = 0.3135$ on `test`) compared to pooling log-odds and preserves exposure to transient window outliers unless tail risks are tracked separately. `[Supported by mathematical derivation]`

---

## 2. Mathematical Formulation of the 7 Aggregation Methods

Given `M = 30` joint parameter+MC draws $P^{(m)}_{r,i} \in \Delta^4$ across $N_r$ windows of recording $r$ and `COST[true, pred]` ([024/decision_024.py#L22-L32](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/024/decision_024.py#L22-L32)):

1. **`majority_vote`**: Hard counts per draw $m$, $P^{\text{vote},(m)}_r(c) = \frac{1}{N_r}\sum_i \mathbb{I}[\arg\max P^{(m)}_{r,i} = c]$. Discards continuous probability strength.
2. **`mean_prob`**: Same-draw arithmetic mean $P^{(m)}_r = \frac{1}{N_r}\sum_i P^{(m)}_{r,i}$ (propagates parameter draw `m` cleanly without pooling across different `theta^(m)`).
3. **`entropy_weighted`** (`024/025` Scheme B): $w_i \propto \max(1 - H(\bar{P}_i)/\ln 5,\, 10^{-6})$, $P^{(m)}_r = \sum_i w_i P^{(m)}_{r,i}$. **Critique**: Fails when out-of-condition errors are *overconfident*, upweighting wrong confident windows! `[Supported by mathematical derivation]`
4. **`median_prob`**: Component-wise median across windows per draw $m$, followed by normalization. Strongly rejects up to `50%` transient non-stationary/corrupted windows.
5. **`trimmed_mean_10`**: Drops bottom and top `10%` of each class coordinate per draw `m` (`_trimmed_mean`, [record_aggregation.py#L28-L36](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/record_aggregation.py#L28-L36)).
6. **`icc_logodds_pool`**: Averages **calibrated node logits** across windows per draw $m$ ($\bar{z}^{(m)}_{k,r} = \frac{1}{N_r}\sum_i z^{(m)}_{k,i}/T_k$) before passing through `fuse_from_node_logits`. Because correlated overlapping windows share the same Bayesian parameter draw `theta^(m)` rather than shrinking epistemic variance artificially as $1/N_r$, this preserves epistemic spread $U_{\text{epi}, r}$ while cleanly aggregating log-odds evidence! `[Supported by mathematical derivation]`
7. **`tail_risk_aware`**: Computes per-window minimum Bayesian cost $r^{\text{win}}_i = \min_c (P_i^\top \text{COST}_{\cdot, c})$, isolates the worst 20% tail ($r^{\text{win}}_i \ge q_{0.80}$), and blends $P^{(m)}_r = 0.80\,\bar{P}^{(m)}_r + 0.20\,\bar{P}^{(m)}_{r,\text{tail}}$ while tracking $R_{\text{acc}, q90}$ across `M = 30` epistemic draws. Explicitly prevents transient severe-fault pulses from being diluted in long recordings. `[Supported by mathematical derivation]`

---

## 3. Empirical Summary Across All 40 Files (`E1_SP_ridge_g005` + `hybrid_plus_mc` + `node_wise_no_bias`)

| Split (`N` files) | Method | File Acc | Mean Conf | Mean `H_r` | Mean `U_epi_r` | Mean `R_acc` | Max `R_acc_q90` |
|---|---|---:|---:|---:|---:|---:|---:|
| `source_oof` (`20`) | `majority_vote` | 19/20 (0.95) | 0.9554 | 0.1377 | 0.0000 | 0.1891 | 1.7637 |
| `source_oof` (`20`) | `mean_prob` | 19/20 (0.95) | 0.8974 | 0.3332 | 0.0129 | 0.5022 | 2.5621 |
| `source_oof` (`20`) | `median_prob` | 19/20 (0.95) | 0.9555 | 0.1618 | 0.0100 | 0.1913 | 1.4203 |
| `source_oof` (`20`) | `icc_logodds_pool` | 19/20 (0.95) | 0.9543 | 0.1701 | 0.0106 | 0.2054 | 1.4074 |
| `source_oof` (`20`) | `tail_risk_aware` | 19/20 (0.95) | 0.8707 | 0.3924 | 0.0168 | 0.6473 | **3.1182** |
| `calib` (`5`) | `mean_prob` | **5/5 (1.00)** | 0.8121 | 0.4924 | 0.0145 | 0.6348 | 1.9689 |
| `calib` (`5`) | `icc_logodds_pool` | **5/5 (1.00)** | 0.8990 | 0.3033 | 0.0185 | 0.3098 | 1.1549 |
| `calib` (`5`) | `tail_risk_aware` | **5/5 (1.00)** | 0.7771 | 0.5387 | 0.0167 | 0.7537 | 2.2672 |
| `test` (`5`) | `mean_prob` | **5/5 (1.00)** | 0.9140 | 0.3135 | 0.0111 | 0.4084 | 1.6362 |
| `test` (`5`) | `icc_logodds_pool` | **5/5 (1.00)** | **0.9737** | **0.1200** | 0.0085 | **0.1269** | **0.8725** |
| `test` (`5`) | `tail_risk_aware` | **5/5 (1.00)** | 0.8847 | 0.3844 | 0.0143 | 0.5503 | 2.0180 |
| `test_ood` (`10`) | `mean_prob` | **10/10 (1.00)** | 0.8970 | 0.3256 | 0.0079 | 0.5293 | 2.1012 |
| `test_ood` (`10`) | `icc_logodds_pool` | **10/10 (1.00)** | **0.9570** | **0.1533** | 0.0077 | **0.2309** | **1.5412** |
| `test_ood` (`10`) | `tail_risk_aware` | **10/10 (1.00)** | 0.8732 | 0.3833 | 0.0100 | 0.6510 | 2.3071 |

### Critical Behavioral Contrast: `icc_logodds_pool` vs `tail_risk_aware`
- **All 7 methods achieve `39/40` (`19/20 source_oof`, `5/5 calib`, `5/5 test`, `10/10 test_ood`)**. The sole file error is `B1_20.MAT` (`source_oof`, true=`broken`, `win_acc = 0.2795`, predicted `root_crack`).
- `icc_logodds_pool` dramatically sharpens certainty on clean/moderate recordings (`test` `mean_H_r: 0.3135 -> 0.1200`, `mean_R_acc: 0.4084 -> 0.1269`), whereas **`B1_20.MAT` is still flagged cleanly (`R_lo_q90 = 1.3309`, `H_r = 0.9176`)** and under `tail_risk_aware` exceeds the review equilibrium `R_acc_q90 = 1.7744 > C_REVIEW (1.5)`.
- Notice **high `R_acc_q90` warnings on correct low-margin Wear files**: `W2_35.MAT` (`win_acc = 0.7412`, `rec_correct = 1`) records `R_acc_q90 = 2.3071` (`tail_risk_aware`) vs `1.5412` (`icc_logodds_pool`). Thus `tail_risk_aware` acts as a conservative anomaly alarm while `icc_logodds_pool` works best as a multi-window reassessment tool. `[Directly supported by experimental evidence]`

---

## 4. Recording-Level Paired Cluster Bootstrap Methodology

Implemented in `paired_cluster_bootstrap` ([record_aggregation.py#L144-L186](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/record_aggregation.py#L144-L186)): pre-aggregates per-file `5x5` confusion tensors (`cm_a_files`, `cm_b_files`), resamples the $F$ files with replacement `n_boot = 2000` times using identical file indices for competing models $A$ and $B$, and computes `[2.5, 97.5]` percentile CIs for Accuracy, Macro-F1, and paired differences $\Delta\text{Acc}_{A-B}$. Even though window counts equal `35,659` (`test`) and `72,302` (`test_ood`), resampling $F=5$ and $F=10$ files yields realistic wide CIs (`~ +/- 4–10 pp`)—making it clear that external specimen expansion is essential for confirmatory hypothesis testing. `[Directly supported by experimental evidence]`

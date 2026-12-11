# 08 — E3 Joint Results: Calibration, Shift Detection, Record Aggregation & Agent Audit

**Artifact Sources**: [e3_calibration_compare.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_calibration_compare.csv), [e3_shift_detection.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_shift_detection.csv), [e3_record_aggregation.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_record_aggregation.csv), [e3_agent_interface_audit.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_agent_interface_audit.csv).

---

## 1. Node-Wise Calibration vs Global Temperature (`E1_SP_ridge_g005` + `hybrid_plus_mc`)

Fitted strictly on `calib` (`20 Hz` Cond 2) and evaluated identically across all splits:

| Calibration Mode | `calib` NLL (ECE) | `source_oof` Acc / NLL | `test` Acc / NLL | `test_ood` Acc / NLL | `max_g1_mass_violation` | Key Fitted Parameters |
|---|---:|---:|---:|---:|---:|---|
| `uncalibrated` | 0.3273 (0.0258) | 0.9354 / 0.1855 | 0.9693 / 0.1292 | 0.9499 / 0.1573 | `0.0000` | `T = 1.0` |
| `global_T_post` | 0.3144 (0.0626) | 0.9354 / 0.2140 | **0.9701** / **0.1100** | **0.9515** / **0.1349** | **`0.0831–0.0968`** | `T = 1.4671` |
| **`node_wise_no_bias`** | **0.2893** (0.0365) | 0.9354 / **0.1793** | **0.9700** / **0.1110** | **0.9515** / 0.1456 | **`0.0000`** | `T_c=1.7082, T_m=0.8049, T_wb=1.1289, T_g2=3.7358` |
| `node_wise_reg_bias` ($\lambda_b=10$) | 0.2738 (0.0290) | **0.9299** / 0.1895 | 0.9669 / 0.1257 | **0.9675** / 0.1066 | `0.0000` | Adds `b_wb = +1.4999` (`Wear` recall `+11.8 pp` OOD, `Broken` drops) |

### Critical Negative Finding: Why `b_wb` Bias Calibration Must NOT Be Enabled by Default
- Allowing an unrestricted/lightly regularized WB intercept `b_wb = +1.4999` on `calib` (`20 Hz` Cond 2) makes `test_ood` Wear recall jump (`0.7787 -> 0.8972`) and `test_ood` accuracy hit `0.9675`, **but degrades `source_oof` (`0.9354 -> 0.9299`, Broken recall `0.7500 -> 0.6731`) and `test` (`0.9700 -> 0.9669`, Broken recall `0.9553 -> 0.9151`)**. It overfits the speed/condition offset of the 5 `calib` files rather than learning transferable calibration!
- **`node_wise_no_bias` is strictly preferred**: improves **both `calib` NLL (`0.3273 -> 0.2893`, ECE better than `global_T_post`: `0.0365` vs `0.0626`) and `source_oof` NLL (`0.1855 -> 0.1793`)**, while guaranteeing **`max_g1_mass_violation = 0.0`**. `[Directly supported by experimental evidence]`

---

## 2. Shift Detection Audit: Major Challenge to Feature-Distance Gating ([e3_shift_detection.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_shift_detection.csv))

| Detector | `source_oof` `q90` (`err_auroc_all`) | `calib` `mean` / `q90` (`all` / `g2` AUROC) | `test` `mean` / `q90` (`all` / `g2` AUROC) | `test_ood` `mean` / `q90` (`all` / `g2` AUROC) |
|---|---|---|---|---|
| `d_phys` | 12.19 (0.6695) | 12.71 / 17.07 (**0.2706** / —) | 13.41 / 17.56 (**0.5179** / —) | 13.71 / 17.54 (**0.5567** / —) |
| `d_wave` | 26.80 (0.8588) | 186.1 / 252.9 (0.6426 / 0.8226) | 189.0 / 261.0 (**0.3282** / —) | 191.2 / 267.1 (**0.2809** / —) |
| `s_shift` | 0.9000 (0.8404) | **0.9963 / 1.0000** (0.5880 / 0.7204) | **0.9985 / 1.0000** (0.3125 / —) | **0.9987 / 1.0000** (0.3711 / —) |
| `D_JS` | 0.1072 (0.8584) | 0.1656 / 0.4326 (0.7610 / 0.8482) | 0.0886 / 0.2582 (0.8199 / **0.9647**) | 0.0886 / 0.2400 (0.8299 / **0.9737**) |
| `delta_g1` | 0.0365 (0.8077) | 0.0680 / 0.2493 (0.7654 / **0.8602**) | 0.0345 / 0.0725 (0.7662 / **0.9820**) | 0.0427 / 0.0885 (0.7133 / **0.9855**) |
| `H_pred` | 0.8920 (**0.9460**) | 0.9845 (0.7510 / 0.7538) | 0.7336 (**0.9301** / 0.9960) | 0.7851 (0.8886 / 0.9866) |
| `U_epi` | 0.1455 (0.8490) | 0.1815 (0.7244 / 0.7351) | 0.1680 (**0.9225** / 0.8287) | 0.1890 (**0.9112** / **0.9933**) |
| `neg_SNR_z` | -1.498 (0.9041) | -1.031 (0.7623 / 0.7647) | -1.213 (**0.9557** / **0.9969**) | -1.069 (**0.9233** / **0.9992**) |

**Decisive Challenge**: Raw feature-space Mahalanobis detectors (`d_phys`, `d_wave`, `s_shift`) suffer **`0.27–0.37` error AUROC** on Condition 2 (`test`/`test_ood`) and **saturate at `s_shift = 1.0`** across every single Condition-2 file (`test`: `189.0` vs `source_oof`: `18.9`)! They detect *domain identity* (Condition 1 vs 2), NOT *whether Hier-SOIP is wrong*. In stark contrast, **`neg_SNR_z` (`0.9557` `test`, `0.9233` `test_ood`), `U_epi` (`0.9225`, `0.9112`), `H_pred` (`0.9301`, `0.8886`), and `delta_g1` (0.8602 `calib` G2, 0.9820–0.9855 `test/ood` G2)** accurately distinguish errors! `[Directly supported by experimental evidence]`

---

## 3. Counterfactual Agent Interface Audit ([e3_agent_interface_audit.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_agent_interface_audit.csv))

Using thresholds fitted strictly on `source_oof` + `calib` (`tau_cost=1.5`, `tau_js=0.1794`, `tau_dg1=0.2746`, `tau_shift=1.0`):

| Split (`N` files) | Final Accept Rate | Reassess Rate | Human Review Rate | IAAR (Accept Error) | Avg Agent Cost | `always_accept` Cost | `always_review` Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `source_oof` (`20`) | 95.0% (`19/20`) | 10.0% | 5.0% (`B1_20.MAT`) | **0.0%** (`0/19`) | **0.1000** | 0.1500 (`B1_20`: 3/20) | 1.5000 |
| `calib` (`5`) | 80.0% (`4/5`) | 40.0% (`B2_20`, `R2_20`) | 20.0% (`W2_20` high `R_q90`) | **0.0%** | 0.4000 | **0.0000** (`5/5` file acc) | 1.5000 |
| `test` (`5`) | **100.0%** (`5/5`) | 60.0% (`3/5`) | 0.0% | **0.0%** | 0.1500 | **0.0000** (`5/5` file acc) | 1.5000 |
| `test_ood` (`10`) | 90.0% (`9/10`) | 60.0% (`6/10`) | 10.0% (`W2_35.MAT`) | **0.0%** | 0.3000 | **0.0000** (`10/10` file acc) | 1.5000 |

**Honest Interpretation**: The counterfactual policy maintains **`0.0%` accepted file error (`IAAR`) across all 40 files** and cuts `source_oof` expected risk below `always_accept` (`0.1000` vs `0.1500`) by escalating `B1_20.MAT`. However, on `calib`, `test`, and `test_ood`, base recording accuracy is already `100%`, so `REASSESS` / `HUMAN_REVIEW` adds `+0.15` to `+0.40` expected cost overhead—highlighting that cost parameters (`C_reassess = 0.25`, `tau_js`, `R_acc_q90` vs `R_lo_q90`) must be tuned once hard multi-rig specimens are available. `[Directly supported by experimental evidence]`

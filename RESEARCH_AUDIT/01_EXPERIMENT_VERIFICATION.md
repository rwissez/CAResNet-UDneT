# 实验产物溯源与独立指标验证报告（`01_EXPERIMENT_VERIFICATION.md`）

> **审计说明**：本报告核查分支 `024`–`027` 的文档、训练日志、检查点、预测产物，利用 `scratch/audit_verify.py` 只读脚本独立复算指标，并对 `025-D`、`026-C3` 进行逐记录（record-by-record）审计。

---

## 1. 跨分支实验产物与完成度清单（Provenance Inventory）

| 分支 / 实验 | 核心产物路径 | 训练/校准集与种子 | 独立验证状态与完成度评级 |
|---|---|---|---|
| **`024` (`E2`, `E2b`, `W`, `P`, `B0`, `B1`, `E1`)** | `024/outputs/run_300win/{comparison.csv, window_transitions.csv, records.csv, gate_report.json, thresholds.json, per_file.csv, RESULTS.md}` | 源域 `train(20)`；`calib(5)` 仅拟温度与阈值；`random_state=0` | **`COMPLETED & INDEPENDENTLY VERIFIED`**。由 `window_transitions.csv` 复算全部 8 模型 5×5 混淆矩阵、窗口 Acc 与 Macro-F1 与 `comparison.csv` **小数点后 4 位 100% 一致**。 |
| **`025` (`A0, A1, A2, B1, B2, C1, C2, D`)** | `025/outputs/window_cache.pt`, `025/outputs/checkpoints/{A1_partial, A2_full}_{fold0..3, full}.pt`, `025/outputs/run_300win/{comparison.csv, uncertainty_metrics.csv, record_decisions.csv, metrics.json, RESULTS.md}` | `MCCAResNet` 从 `015/oof/fold_{k}` 及 `stage_a.pt` 微调（`A1` `lr=5e-5, 15ep`）；`ScaleHead`（`12ep`）；`seed=0..3`；Refiner 在 `source_oof` 训 40ep；`calib` 仅拟合 $T_{\text{post}}$ 与门限 | **`COMPLETED WITH PARTIAL PROVENANCE`**。`A1_partial_full.pt` 前向推理在 `test` 复现 `0.6753 == 0.6753`（`INDEPENDENTLY VERIFIED`）；`025/tests/test_025.py` `5/5` 通过；**缺陷**：未保存 `ScaleHead` 权重（`sh_*.pt`）、`UncertaintyRefiner` 权重及每窗 `.npz` 预测概率矩阵，故 `B1/B2/C1/C2` 窗口级校准与误差排序指标评级为 `SUPPORTED BY EXISTING LOGS`。`025-D` 逐记录决策表完整可核查（`INDEPENDENTLY VERIFIED`）。 |
| **`026` (`Base, A1, A2, A3, B1, B2, C1, C2, C3`)** | `026/outputs/run_300win/{comparison.csv, record_decisions.csv, metrics.json, RESULTS.md}` | 纯确定性凸优化 / 特征变换：`alpha, eta, C_wb, lam, beta, Scheme` 全由源域 4-speed LOSO 选定；无神经网络重训，`random_state=0` | **`COMPLETED & INDEPENDENTLY VERIFIED`**。本轮审计脚本独立重载 `015 + features_300` 重新求解 `026_A2`、`026_B1`、`024_E2b` 并验证 `{1, 4}` `ROC-AUC`、混淆矩阵、分区保持与 `record_decisions.csv` 全部对齐。未保存每窗 `.npz` 概率文件（因纯确定性故可无损重构）。 |
| **`027-A` (`attn, gap_gmp, flatten, gap`)** | `027/outputs/formal_20261210/A/{pooling_comparison.csv, selection.json, head2_full.pt, *_fold*.pt, source_oof.csv, calib.csv, test.csv, test_ood.csv}` | 从 `015/oof/fold_{k}/stage_a_best.pt` 提取特征并冻结核头训练 40ep（`gap_gmp` 胜出） | **`COMPLETED & INDEPENDENTLY VERIFIED`**（仅限 Group 2 二分类头）。四个 CSV 预测行齐全且已由本轮脚本独立复算。注：`027/tests` 需以仓库根为 `cwd` 运行（该条件下 `6/6` 通过），若在父目录直接运行会因未注入 `sys.path` 报 `No module named 'windgear'`。 |
| **`027-B_last`** | `027/outputs/formal_20261210/B_last/{fold0..3.pt, source_oof.csv}` | 4 折 OOF（20ep） | **`PARTIALLY COMPLETED`**。仅有 `source_oof.csv`，缺 `full.pt` 及 `calib/test/test_ood` 预测。 |
| **`027-B_full, C, D, E`** | 仅见 `smoke_20261210/` 与 `smoke_d/`（`--max-steps` 冒烟测试） | 在 `formal_20261210` 运行 `B_full` 时报错退出：`RuntimeError: CUDA unavailable (Error 1: invalid argument)`（`train.stderr.log` L11–39） | **`FAILED / NOT EXECUTED FORMALLY`**。**严禁**将 `smoke_20261210` 或 `smoke_d` 作为正式研究结论。 |

---

## 2. 跨分支核心指标独立对比（`INDEPENDENTLY VERIFIED` / `SUPPORTED BY EXISTING LOGS`）

> 所有结果严格分拆为四个集合；`test_ood` 标注为**探索性验证**。

### 2.1 `source_oof`（Condition 1，20 文件 / 6,000 窗，4-Speed LOSO OOF）

| 模型 | 窗口 Acc | Macro-F1 | 文件票决 / 概率 | Wear Rec / Prec | Broken Harm | ECE | NLL | Err AUROC (Ent) | 证据状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `024_W_only` | 94.07% | 0.9397 | 20/20 | 99.67% / 88.99% | 124 | 0.3104 | 0.5328 | — | `INDEPENDENTLY VERIFIED` |
| `024_P_only` | 96.03% | 0.9606 | 20/20 | 98.50% / 98.09% | 127 | 0.2482 | 0.3780 | — | `INDEPENDENTLY VERIFIED` |
| `024_E2` | 97.48% | 0.9746 | 20/20 | 98.50% / 98.09% | 117 | 0.1196 | 0.1853 | 0.9353 | `INDEPENDENTLY VERIFIED` |
| `024_E2b` | 97.57% | 0.9755 | 20/20 | 97.75% / 99.15% | 103 | 0.1138 | 0.1772 | 0.9320 | `INDEPENDENTLY VERIFIED` |
| `025_A1_W_partial` | 96.08% | 0.9606 | 20/20 | 98.08% / 91.74% | 86 | 0.0128 | 0.1762 | 0.9066 | `SUPPORTED BY EXISTING LOGS` |
| `025_C1_propE2b` | 97.35% | 0.9733 | 20/20 | 97.58% / 98.99% | 115 | 0.0787 | 0.1404 | 0.9492 | `SUPPORTED BY EXISTING LOGS` |
| `025_C2_refined` | 97.43% | 0.9742 | 20/20 | 97.58% / 98.99% | 110 | 0.0796 | **0.1400** | 0.9491 | `SUPPORTED BY EXISTING LOGS` |
| `026_A2_meanAlign` | **99.68%** | **0.9968** | 20/20 | 100.0% / 100.0% | **14** | 0.1695 | 0.2009 | 0.9493 | `INDEPENDENTLY VERIFIED` |
| `026_B1_hierCal` | 91.50% | 0.9106 | 18/20 | 100.0% / 71.01% | **507** | **0.0391** | 0.1678 | **0.9617** | `INDEPENDENTLY VERIFIED` |

### 2.2 `calib`（Condition 2 @ 20 Hz，5 文件 / 1,500 窗）与 `test`（Condition 2 @ 25 Hz，5 文件 / 1,500 窗）

| Split | 模型 | 窗口 Acc | Macro-F1 | 文件概率 | Healthy Rec | Broken Rec | Wear Rec / Prec | Broken Harm | ECE | NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `calib` | `024_E2b` | 79.33% | 0.7490 | 4/5 | 98.33% | 87.00% | 12.33% / 100% | 39 | 0.0699 | 0.5125 |
| `calib` | `025_C1_propE2b` | 79.33% | 0.7475 | 4/5 | 99.33% | 87.33% | 12.00% / 100% | 38 | 0.0468 | 0.5333 |
| `calib` | `025_C2_refined` | 79.53% | 0.7503 | 4/5 | 99.33% | 88.00% | 12.33% / 100% | 36 | 0.0447 | 0.5332 |
| `calib` | `026_A2_meanAlign` | 78.53% | 0.7320 | 4/5 | 96.67% | 92.33% | 4.67% / 100% | 23 | 0.1057 | 0.5910 |
| `calib` | `026_B1_hierCal` | **94.47%** | **0.9444** | **5/5** | 96.67% | 85.00% | **91.67%** / 94.50% | 45 | **0.0122** | **0.1601** |
| `test` | `024_E2b` | 87.27% | 0.8658 | 4/5 | 95.00% | 94.33% | 47.33% / 100% | 17 | 0.0921 | 0.3523 |
| `test` | `025_A1_W_partial` | 67.53% | 0.6040 | 3/5 | 99.33% | 41.67% | 0.00% / — | 175 | 0.2703 | 3.1740 |
| `test` | `025_C1_propE2b` | 88.67% | 0.8813 | **5/5** | **96.67%** | 94.67% | 52.33% / 100% | 16 | 0.0662 | 0.3031 |
| `test` | `025_C2_refined` | 88.53% | 0.8798 | **5/5** | 96.33% | **95.00%** | 51.67% / 100% | **15** | 0.0646 | 0.3039 |
| `test` | `026_A2_meanAlign` | 80.40% | 0.7659 | 4/5 | 92.33% | 98.00% | 12.00% / 100% | 6 | 0.0764 | 0.5015 |
| `test` | `026_B1_hierCal` | **93.20%** | **0.9308** | **5/5** | 92.33% | 74.33% | **99.67%** / 81.69% | **77** | **0.0179** | **0.1531** |
| `test` | `026_B2_regBCTS` | 93.33% | 0.9346 | 5/5 | 99.33% | 89.00% | 97.00% / 76.98% | 33 | 0.0947 | 0.2369 |

### 2.3 探索性目标集 `test_ood`（Condition 2 @ 30/35 Hz，10 文件 / 3,000 窗）

| 模型 | 窗口 Acc | Macro-F1 | 文件概率 | Healthy Rec | Broken Rec | Missing Rec | Wear Rec / Prec | Broken Harm | ECE | NLL | Err AUROC (Ent) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `024_E2b` | 88.53% | 0.8828 | **10/10** | 85.50% | **96.83%** | **100.0%** | 60.67% / 100% | 19 | 0.0959 | 0.3556 | 0.8829 |
| `025_A1_W_partial` | 61.60% | 0.5647 | 7/10 | 63.67% | 48.00% | 96.33% | 0.00% / — | 312 | 0.3309 | 3.7821 | 0.7098 |
| `025_C1_propE2b` | **90.37%** | **0.9007** | **10/10** | **95.00%** | 96.50% | **100.0%** | 60.50% / 100% | 21 | 0.0763 | **0.2838** | 0.9117 |
| `025_C2_refined` | 90.30% | 0.8999 | **10/10** | **95.00%** | **96.83%** | **100.0%** | 59.83% / 100% | **19** | 0.0763 | 0.2845 | **0.9135** |
| `026_A2_meanAlign` | 82.33% | 0.8071 | 9/10 | 83.83% | 99.67% | 99.83% | 30.83% / 99.46% | **2** | 0.0928 | 0.5326 | 0.7427 |
| `026_A3_coralAbl` | 84.20% | 0.8340 | 9/10 | 82.83% | 99.67% | 99.33% | 42.00% / 98.44% | **2** | 0.1165 | 0.5097 | 0.7035 |
| `026_B1_hierCal` | 89.40% | 0.8921 | 9/10 | 83.83% | 67.17% | 99.83% | **98.00%** / 74.90% | **197** | **0.0224** | 0.3299 | 0.8547 |
| `026_B2_regBCTS` | 78.10% | 0.7669 | 8/10 | 93.50% | 80.50% | **26.33%** | 95.67% / 50.40% | 117 | 0.0259 | 0.4754 | 0.6989 |

> **关键发现（`027-A` 正式产物独立复算，`INDEPENDENTLY VERIFIED`）**：`027-A` 获胜头 `gap_gmp` 仅在 Group-2 (`healthy` vs `root_crack`) 上评估：`source_oof`（`8` 文件/`2,400` 窗）Acc = **100.0%**, Record = **8/8**；`calib`（`2` 文件/`600` 窗）Acc = **96.33%**（`healthy 100%, root_crack 92.67%`）, Record = **2/2**；`test`（`2` 文件/`600` 窗）Acc = **100.0%**, Record = **2/2**；探索性 `test_ood`（`4` 文件/`1,200` 窗）Acc = **99.50%**（`healthy 99.00%, root_crack 100.0%`）, Record = **4/4**。注意在 `calib` 上 `027-A` 分母仅 `2` 条记录，且 `source_oof` 行和最大舍入误差为 `1.12e-7`（引发 `train.stderr.log` L1–10 的 `log_loss` 警告）。

---

## 3. 逐记录智能体决策独立审计（`025-D` vs `026-C3`）

严格区分四个统计口径：(1) 全体记录模型预测准确率（分子/总记录数）；(2) 自动接受（含重评估后接受）样本准确率；(3) 实际执行物理重评估样本准确率；(4) 移交人工复核样本占比（**绝不计作模型自主正确预测**）。全部指标由 `025/outputs/run_300win/record_decisions.csv` 与 `026/outputs/run_300win/record_decisions.csv` 独立核实（`INDEPENDENTLY VERIFIED`）。

### 3.1 `025-D`（3 路路由，仅触发 `physics_reassess` 标签而未执行后续引擎）

| Split | 总记录数 $N$ | 总体预测 Acc | 自动接受 (`accept`) | 接受 Acc (`accepted`) | 路由重评估 (`physics_reassess`) | 重评估是否实际执行 | 人工复核 (`human_review`) | 实际策略成本 (`policy_cost`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `source_oof` | 20 | 20/20 (100%) | 13/20 (65%) | 13/13 (100%) | 7/20 (`B1_20, W1_20..35, B1_35, M1_35`) | **否**（按 `C_review=1.5` 计费） | 0/20 (0%) | 0.525 |
| `calib` | 5 | 4/5 (80%) | 2/5 (40%) | 2/2 (100%) | 2/5 (`B2_20, R2_20`) | **否** | 1/5 (`W2_20`, 预测错成 `broken`!) | 0.900 |
| `test` | 5 | 5/5 (100%) | 3/5 (60%) | 3/3 (100%) | 1/5 (`B2_25`) | **否** | 1/5 (`W2_25`) | 0.600 |
| `test_ood` (探索) | 10 | 10/10 (100%) | 4/10 (40%) | 4/4 (100%) | 4/10 (`N2_30, N2_35, B2_30, B2_35`) | **否** | 2/10 (`W2_30, W2_35`) | 0.900 |

### 3.2 `026-C3`（`Scheme B + 16-rev`，真实执行 `.MAT` 16 转重评估）

| Split | 总记录数 $N$ | 总体预测 Acc | 初始直通 (`accept`) | 16 转实际执行 (`reassess`) | 重评估后接受 Acc | 总自主接受 Acc | 人工复核 (`human_review`) | 实际策略成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `source_oof` | 20 | **17/20 (85%)** | 13/20 | 5/20 (`W1_20, B1_25, B1_30, B1_35, W1_35`) | **2/5 (40%!)** (`B1_25/30/35` 被 16 转误判为 `wear`) | 15/18 (83.33%) | 2/20 (`W1_25, W1_30`, 均预测正确) | 0.900 |
| `calib` | 5 | 5/5 (100%) | 3/5 | 1/5 (`W2_20`) | 1/1 (100%) | 4/4 (100%) | 1/5 (`B2_20`) | 0.300 |
| `test` | 5 | 5/5 (100%) | 3/5 | 2/5 (`B2_25, W2_25`) | 2/2 (100%) | 5/5 (100%) | 0/5 (0%) | **0.000** |
| `test_ood` (探索) | 10 | **10/10 (100%)** | 4/10 | 4/10 (`B2_30, B2_35, W2_30, W2_35`) | **3/3 接受** (`B2_35` 重评估后仍 margin/cost 不足→安全移交人工!) | 7/7 (100%) | 3/10 (`N2_30, N2_35, B2_35`) | **0.450** |

> **关键审计发现**：(1) `026-C3` 在 `test` 和 `test_ood` 上因 `16-rev` 真实执行实现了 `0` 漏报与较低成本，但在 **`source_oof`（`20` 条）上暴露严重反例**：由于继承了 `026-B1` 在 `calib` 拟合的高磨损偏置 (`b_wb=+3.5747`)，`16-rev` 在 `B1_25, B1_30, B1_35` 三条真实断齿记录上高置信地判成了 `wear`，导致 **3/5 重评估失败**，选择性风险升至 `16.67%`（`INDEPENDENTLY VERIFIED`）；(2) 在 `025-D` 中，`calib` 的 `W2_20` 被误判为 `broken` 并靠 `tau_epi_r`/`tau_alea_r`/`E_accept` 成功拦截至 `human_review`，说明其安全门限有效但并非依赖重评估。

---

## 4. 已发现的实现问题与数据一致性核查汇总

1. **`027/outputs/formal_20261210` 训练中断**：`CUDA unavailable` 导致 `B_full / C / D / E` 未完成，`027` 无法作为 5 分类完整基线参与横评（需标为未完成）。
2. **`027/train_waveform.py` 概率未显式 float64 归一**：`softmax(1)` 的 `float32` 概率直接进 `sklearn.metrics.log_loss` 产生 `1.1e-7` 行和偏差警告（非致命但应在后续修复）。
3. **`025` 未落盘全量窗口概率与 `ScaleHead` 权重**：导致无法在不重跑推理的情况下独立绘制可靠性曲线，仅可通过日志/汇总 CSV 审核，属**可复现性溯源不足**。
4. **`026/run_026.py` 已在前期自查修复过一次 `PCOLS` 列序错位**：本轮复算确认当前 `026/outputs/run_300win/` 已是基于对齐后 `PCOLS` 产出的有效版本（`026-Base` 与 `024/E2b` 最大误差 `1.11e-16`）。

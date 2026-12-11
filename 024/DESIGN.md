# 024 因子化层次后验、折外磨损审计与记录级决策

以 `b214185`（`015/b/outputs_40/pipeline` 4096/2048 冻结基座）及同中心 8 转 60 维物理分支为基准，统一到 300 窗口 × 40 文件（12,000 窗口）口径。

## 核心问题修正

1. **基线与泄漏审计（`B0` / `B1` / `E1`）**：`023` 的 `wear vs broken` 二判别（`B1`）在样本内选择阈值 `tau=0.0330`。按外层速度留出 + 内层速度折外重新审计时，由于源域 `P` 的 `wear` 召回已达 98.5%，落入 `p_pred==1`（或 `route_pred==1`）候选集中的真实 `wear` 极少，导致 3/4 折及全源域折外均找不到满足精确率 ≥95% 的阈值（`tau_E1 = None`），`E1` 安全回退至 `B0`（OOD 81.17%，8/10 文件）。
2. **因子化层次后验（`E2` / `E2b`）**：`P_fault3` 硬切换破坏概率划分一致性（当 `P` 判 `root_crack` 时仍允许 `W` 回退输出 `broken`）。`E2` 改用严格全概率因子化：
   - 齿面故障组 `{broken, missing_tooth, wear}` 保留 `P` 的边缘质量；
   - 非齿故障组 `{healthy, root_crack}` 由 `P` 提供组总概率，组内条件分布由 `W` 划分；
   - `E2b` 在 `{broken, wear}` 内部接入源域折外训练的连续 `wear_vs_broken` 概率 `q_wear`，无需脆弱的硬阈值 `tau`；
   - 仅在因子化后于 `calib` 上拟合单一联合温度 `T_post`（避免融合前独立过度平滑）。
3. **记录级决策修正（`decision_024.py`）**：修正 `022/decision.py` 中 `d_phys` 误用 `p_prob.argmax()`、`high_window_entropy` 阈值误用及 `n=5` 漂移与门压低覆盖率的缺陷；保留 `d_healthy` 为诊断列，比较 `D0_maxp` 与熵、期望代价、分支分歧及健康距离在 50/60/70/80/100% 覆盖率及实际业务代价下的表现。

## 产物与状态

- 状态：**已实现并完成 300 窗口 × 40 文件验证（`exploratory_verification`）**。
- 入口：`024/run_024.py`（依赖 `024/routing_factorized.py`、`024/nested_wear.py`、`024/decision_024.py`）。
- 单测：`024/tests/test_024.py`。
- 结果：`024/outputs/run_300win/RESULTS.md`、`comparison.csv`、`per_file.csv`、`folds.csv`、`oof_scores.csv`、`thresholds.json`、`window_transitions.csv`、`records.csv`、`risk_coverage.csv`、`gate_report.json`、`diagnosis_examples.json`、`protocol.json`。

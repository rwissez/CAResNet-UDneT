# 024 实验执行设置

状态：**已执行完成（`b214185` 基线，输出位于 `024/outputs/run_300win/`）**。详见 [RESULTS.md](outputs/run_300win/RESULTS.md)。

## 第一性原理与可证伪问题

1. **审计 `023` 磨损二判别**：在 300 窗口 × 40 文件统一口径（冻结 `015` 4096-pt `W` + 同中心 8 转 60 维 `P`）上，检验样本内阈值 `B1` 与严格嵌套速度留出 `E1` 是否可迁移。实测 `E1` 在 `p_pred==1` 与 `route_pred==1` 两种门控下全源域折外 `tau = None`，安全回退至 `B0`。
2. **检验因子化层次后验（`E2` / `E2b`）**：用全概率划分一致性消除 `P_fault3` 的 `healthy→broken` 泄漏，并以单一 `calib` 联合温度取代融合前各自温度缩放。
3. **验证记录级决策与业务代价**：修复 `022/decision.py` 的 `d_phys` 与理由码缺陷后，比较 `B0`、`E2`、`E2b` 在实际冻结策略与事后 50/60/70/80/100% 排序下的风险、覆盖率及期望代价。

| 对照 | 固定内容 | 变化 | 实测 OOD（3000 窗 / 10 文件） |
|---|---|---|---|
| `B0` | `W` + `P` | `P_fault3` 硬路由 | 81.17% / 8/10 / healthy 52.5% / wear 56.7% |
| `B1` | 同批窗口 | `023` 样本内 `tau=0.0330` | 89.13% / 9/10 / wear 97.0%（含样本内选参泄漏） |
| `E1` | 同批窗口 | 严格嵌套速度 OOF 选阈值 | `tau=None`，安全回退至 `B0`（81.17% / 8/10） |
| `E2` | 同批窗口 | 因子化层次后验 + 联合温度 `T_post` | **87.73% / 9/10 / healthy 85.5% / ECE 0.0886** |
| `E2b` | 同批窗口 | `E2` + 连续源域 OOF `q_wear` | **88.53% / 10/10 / healthy 85.5% / wear 60.7%** |

## 数据与防泄漏

- 源域 `train`（工况 1，20 文件，6000 窗口）仅用于拟合 `P`、嵌套折外 `wear_vs_broken`、移位与原型统计量；`calib`（工况 2 @ 20 Hz，5 文件，1500 窗口）仅用于拟合标量温度及记录级阈值；`test`（5 文件）和 `test_ood`（10 文件）只评分不参与拟合。
- 全流程通过 `sample_id` 与 `window_sha256` 一一对齐校验；由于既有目标文件曾在前期探索中查看过，所有目标域数字标注为探索性验证。

## 执行命令与产物

```powershell
& "C:\Users\34748\AppData\Local\Python\bin\python.exe" 024/run_024.py --pipeline 015/b/outputs_40/pipeline --features 024/outputs/features_300 --out 024/outputs/run_300win --overwrite
```

产物位于 `024/outputs/run_300win/`：`protocol.json`、`folds.csv`、`oof_scores.csv`、`thresholds.json`、`comparison.csv`、`per_file.csv`、`window_transitions.csv`、`records.csv`、`risk_coverage.csv`、`gate_report.json`、`diagnosis_examples.json`、`RESULTS.md`。

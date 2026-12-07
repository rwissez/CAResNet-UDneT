# 022 设计文档：记录级不确定性与 Agent 决策接口

> 状态：设计阶段，尚未实现。
> 上游：001/007 已有窗口级温度校准、熵、风险—覆盖率；014 的置信度在错样本上仍约 0.96；熵在工况漂移上的 AUROC 仅 0.60–0.75。
> 首轮修订：输入改为 021 的类条件路由输出，不再使用学习门控的融合概率；healthy 是主要复核对象。详见第 13 节。
> 本文档回答：**怎样把窗口级输出变成一条记录级的、可校准的“自动诊断 / 请求人工”决策，并给 Agent 一个稳定的结构化接口。**

---

## 0. 一句话

Agent 需要的不是“熵”，而是一个**记录级后验 + 三路不确定性 + 代价敏感决策 + 可追溯理由**。022 的输出是一个 JSON：类别、概率、alea/epi/shift/physical、`accept|review`、以及为什么。

---

## 1. 第一性原理约束

| 约束 | 事实 | 对设计的含义 |
|---|---|---|
| 决策单元 | 现场按“一条记录/一个文件”决策，不按窗口 | 先聚合到记录级，再决策 |
| 窗口相关 | 300 窗口来自同一段 318 s 记录，有效 N≈1 | 窗口级置信区间会严重过窄；记录级报告 |
| 校准样本 | calib 只有 5 条记录（工况 2、20 Hz） | 90% conformal 覆盖率不现实；目标 80%，报告精确二项 CI |
| 错误代价不对称 | 磨损→健康/缺齿、断齿→健康的漏检代价高于误报 | 用代价矩阵，不用单一准确率 |
| 熵不是漂移检测器 | 35 Hz OOD 的熵 AUROC 0.60–0.75 | 加特征距离/物理有效性，不能只靠熵 |
| 过度自信 | 错样本置信度 0.88–0.96 | 必须校准后再决策；校准只在 calib |
| 可追溯 | 竞赛/工程都要求解释 | 输出理由码与证据摘要，不只给一个分数 |

---

## 2. 可证伪假设

- **H1**：记录级聚合（概率平均/门控）比单窗口随机抽样更稳定，文件级 AURC 优于窗口级。
- **H2**：alea/epi/shift/physical 四路分数中，至少两路对“记录错误”有独立信号（AUROC ≥0.65）。
- **H3**：代价敏感策略在 80% 自动接受率下，接受集错误率 ≤10%，磨损类复核率 ≥80%。
- **H4**：如果 022 的 AURC 不优于“校准后的 max-p 阈值”，说明当前不确定性分解没有增量，回退到简单 max-p + 固定复核规则。

---

## 3. 输入

来自 019/021 的逐窗口输出：

| 字段 | shape | 来源 |
|---|---|---|
| `z_w` | `[N,5]` | 波形分支 logits |
| `z_p` | `[N,5]` | 物理分支 logits（可选） |
| `p_final` | `[N,5]` | 融合/校准后的概率 |
| `f_w` | `[N,192]` | 波形池化特征（用于 shift） |
| `valid` | `[N]` | 物理有效性 |
| `speed` | `[N]` | 估计/名义转速 |
| `file` | `[N]` | 记录 ID |
| `y` | `[N]` | 仅评估用，不进入决策 |

若没有 3-seed 集成，用 MC Dropout（T=20）作为 alea/epi 的退路；报告中注明。

---

## 4. 记录级聚合

对每条记录的 300 个窗口：

```
u_i = 归一化后的窗口不确定性（默认 H(p_i)/ln5）
方案 A：P = mean_i p_i
方案 B：w_i = 1 - u_i；P = Σ w_i p_i / Σ w_i
方案 C：先平滑 p_{i-1},p_i,p_{i+1}，再 B
```

- 默认 B（与 007 的 gate 聚合一致）；A/C 做消融。
- 记录级熵：`H_r = H(P)`。
- 高不确定窗口比例：`r_hi = mean_i(u_i > q90_train)`。
- 记录级置信度：`c_r = max(P)`。
- 不把窗口级阈值直接套到记录级；记录级阈值单独在 calib 上选。

---

## 5. 不确定性分解

### 5.1 总/偶然/认知

```
P_t = softmax(z_t/T), t=1..S            # S=3 seeds 或 MC=20
H_total = H(mean_t P_t)
H_alea  = mean_t H(P_t)
H_epi   = max(H_total - H_alea, 0)
```

- 归一化：`H/ln5`，便于跨记录比较。
- 只在 calib 上拟合温度 `T`；test/OOD 不重拟合。

### 5.2 工况漂移分

```
f̄ = mean over windows of f_w          # [192]
d_shift = Mahalanobis(f̄; μ_train, Σ_train)
```

- 在源域 train 的 20 文件上拟合 `μ, Σ`（收缩协方差，避免奇异）。
- 用经验分位数映射到 [0,1]；`shift_high = d_shift > q95(train)`。
- 不用测试标签；不把 `d_shift` 直接当错误概率。

### 5.3 物理一致性分

```
d_phys = distance(evidence, prototype[pred_class]) / scale
valid   = 020 的 speed_valid & 021 的 valid
```

- 只对缺齿使用 012 的硬边界（2.8422）；其他类用原型距离。
- `physical_inconsistent = (not valid) or d_phys > q95(train)`
- 该分数只用于“提高复核概率”，不单独改类别。

### 5.4 记录级特征向量

```
x_r = [H_total, H_alea, H_epi, d_shift, d_phys, c_r, r_hi, valid, speed_norm]
```

9 维，给决策层用；不要用 300 维窗口特征，避免过拟合。

---

## 6. 决策策略

### 6.1 代价矩阵（默认，可配置）

| 真实 \ 预测 | healthy | broken | missing_tooth | root_crack | wear |
|---|---:|---:|---:|---:|---:|
| healthy | 0 | 2 | 2 | 2 | 2 |
| broken | 10 | 0 | 3 | 3 | 5 |
| missing_tooth | 8 | 3 | 0 | 3 | 4 |
| root_crack | 8 | 3 | 3 | 0 | 4 |
| wear | 12 | 5 | 6 | 5 | 0 |

- 复核成本 `c_review = 1.5`（相对于一次正确诊断的成本 0）。
- 代价是工程假设，不是数据拟合；在报告中做 ±50% 敏感性分析。

### 6.2 接受规则

```
pred = argmax P
E_accept = Σ_c P_c * C[c, pred]
accept = (E_accept <= c_review) and (u_r <= τ) and (not shift_high) and (not physical_inconsistent)
```

- `u_r` 可以是 `H_total` 或校准后的 `1-c_r`；在 calib 上选。
- `τ` 由“目标覆盖率 80% + 风险上限”双约束选：
  - 先按覆盖率分位数取 τ；
  - 若接受集风险 >10%，收紧 τ；
  - 若接受率 <60%，放宽风险上限并报告。
- 备选：split conformal（记录级）：
  - 非一致性分数 `s = 1 - P[y]`；
  - 阈值 `q = s_(ceil((n+1)(1-α)))/n`，n=5、α=0.2 → 取第 5 个（最大）分数；
  - 预测集 `{c: 1-P[c] <= q}`；集合大小 >1 或为空 → review。
  - 明确写：n=5 时 80% 覆盖率的估计非常粗，只能作为开发性结果。

### 6.3 理由码

输出 `reasons` 数组，至少包含：

```
"high_epistemic"       H_epi > q90
"domain_shift"         d_shift > q95
"physical_invalid"     valid == false
"physical_inconsistent" d_phys > q95
"low_margin"           c_r - second_prob < 0.1
"high_window_entropy"  r_hi > 0.2
"cost_exceeds_review"  E_accept > c_review
```

Agent 用理由码决定：直接接受、请求人工、请求更多数据、或降级到保守类别。

---

## 7. Agent 接口

### 7.1 JSON schema

```json
{
  "record_id": "W2_35",
  "predicted_class": "wear",
  "probabilities": {
    "healthy": 0.01, "broken": 0.03, "missing_tooth": 0.12,
    "root_crack": 0.04, "wear": 0.80
  },
  "uncertainty": {
    "total": 0.31,
    "aleatoric": 0.18,
    "epistemic": 0.13,
    "shift": 0.72,
    "physical": 0.44
  },
  "decision": "review",
  "reasons": ["domain_shift", "low_margin"],
  "evidence": {
    "n_windows": 300,
    "high_uncertainty_ratio": 0.24,
    "order_peaks": {"band2_fault_h1": 2.1, "band2_side_h1": 1.3},
    "speed_est_hz": 34.9,
    "speed_valid": true
  },
  "model": {
    "version": "021-run-...",
    "calibration": "temperature",
    "temperature": 4.2,
    "adaptation_mode": "zero-shot"
  }
}
```

### 7.2 服务边界

```
022/service.py
  predict_record(mat_path) -> Diagnosis
  batch_predict(dir) -> [Diagnosis]
  explain(record_id) -> JSON   # 复用已落盘的逐窗证据
```

- Agent 只消费 `Diagnosis`，不直接读 logits。
- 所有决策必须能回到逐窗 CSV（`022/outputs/<run>/windows/{record}.csv`）。
- 不在服务层重新拟合温度/阈值；加载 022 训练时固化的校准参数。

---

## 8. 评价与验收门

### 8.1 指标

| 指标 | 口径 |
|---|---|
| 记录级准确率 | 文件级，bootstrap 95% CI |
| 接受集错误率 @80% 覆盖率 | selective risk |
| 磨损复核率 | wear 记录中 `review` 的比例 |
| AURC | 记录级风险—覆盖率曲线下面积 |
| ECE | 记录级；5–15 条记录时附精确二项 CI，不强行报小数点 |
| 理由码命中率 | 每个理由码对应的实际错误率 |
| 与 max-p 基线对比 | AURC、相同覆盖率下的错误率 |

### 8.2 验收门

必须同时满足：

1. 80% 自动接受率下，接受集错误率 ≤10%；
2. 磨损类复核率 ≥80%；
3. 记录级 AURC 优于“校准后 max-p 阈值”；
4. 至少两个不确定性分量对错误有独立信号（AUROC ≥0.65）；
5. JSON schema 通过校验，理由码能覆盖 ≥90% 的 review 记录。

任一条不满足 → 回退到“校准 max-p + 固定规则（wear/低 margin 必复核）”，并在报告中明确 022 的分解没有增量。

---

## 9. 代码边界

```
022/
  aggregate.py     窗口→记录聚合，A/B/C 三方案
  uncertainty.py   alea/epi/shift/physical
  policy.py        代价矩阵、阈值、conformal、理由码
  schema.py        Diagnosis dataclass + JSON schema 校验
  service.py       predict_record / batch_predict / explain
  train_calibrate.py  在 calib 上拟合温度、τ、q90/q95
  evaluate.py      记录级指标、AURC、选择性风险、bootstrap
  tests/
    test_schema.py
    test_policy_cost.py
    test_conformal_small_n.py
    test_aggregation.py
  outputs/
    <run>/calibration.json
    <run>/records.csv
    <run>/windows/{record}.csv
    <run>/risk_coverage.csv
    <run>/diagnosis_examples.json
```

- 校准参数只写 `calibration.json`；不允许在推理时用 test 重新拟合。
- `schema.py` 是 Agent 与模型之间的契约；任何字段变更都要升版本号。
- 单测覆盖：空记录、单窗口、全同概率、n=5 conformal、代价矩阵边界。

---

## 10. 风险与回退

| 风险 | 表现 | 回退 |
|---|---|---|
| calib 只有 5 条记录 | 阈值/覆盖率不稳 | 目标 80%，报告精确 CI；用源域 calib 记录做辅助 |
| 集成权重缺失 | 只有单模型 | 用 MC Dropout；报告中降级 alea/epi 的结论 |
| 代价矩阵主观 | 结果对代价敏感 | ±50% 敏感性分析；给出保守/激进两套策略 |
| 理由码过多 | Agent 无法决策 | 只保留 4 个主理由：shift、epi、physical、low_margin |
| 记录级 ECE 不可估 | 5–15 条记录 | 不强行报 ECE；用风险—覆盖率与选择性风险 |
| 单工件 | 无法验证跨工件 | 报告中明确边界 |

---

## 11. 实施步骤

1. 定义 `Diagnosis` schema 与单测（0.5 天）。
2. 实现 A/B/C 聚合与记录级指标（0.5 天）。
3. 实现 alea/epi/shift/physical 与 calib 拟合（1 天）。
4. 实现代价策略、阈值、conformal、理由码（1 天）。
5. 在 021 的输出上评估，做 max-p 基线与消融（1 天）。
6. 写示例 JSON、风险—覆盖率图、报告（0.5 天）。

总计约 3–4 天。

---

## 12. 对总目标的贡献

- 把“不确定性”从窗口级标量变成**记录级、可解释、可执行的决策**。
- 给 Agent 一个稳定的 JSON 契约，能回答“这次能不能自动诊断、为什么、该找谁复核”。
- 给竞赛一个可演示的价值点：不是“模型有多准”，而是“模型知道自己什么时候不准，并且知道该怎么做”。

---

## 13. 首轮修订：基于 021 类条件路由

021 的首轮结果改变了 022 的输入前提：

| 方法 | OOD 30/35 | 文件级 | 磨损召回 |
|---|---:|---:|---:|
| W only | 53.8% | 5/10 | 0% |
| 学习型标量门控 | 57.1% | 6/10 | 0% |
| 类条件路由 `P_fault3` | **81.7%** | **8/10** | **66.7%** |

剩余错误以 **healthy** 为主：P 对 healthy 0/48，W 22/48，healthy 文件级仍错。P 的 wear 精确率 100%、missing 100%，但 broken 精确率 68.6%（16 个 wear 被判成 broken）。

因此 022 做三条修订：

1. **输入改为路由后的类别与置信度**，不再使用学习门控的融合概率。`Diagnosis` 增加：
   - `route`：`W` / `P_fault3`；
   - `selected_branch`：最终采用的分支；
   - `branch_confidence`：被选中分支对该类的校准置信度；
   - `w_p_disagreement`：W 与 P 的预测是否一致、最大概率差。
2. **记录级置信度用“被选中分支的校准置信度”**，而不是融合后的 max-p；W/P 分歧作为独立证据。这样避免把 P 的高置信 healthy→root_crack 与 W 的高置信 broken→root_crack 混成一个不可解释的分数。
3. **复核策略优先 healthy**：
   - 路由为 W 且 healthy 置信度低于阈值，或 W/P 在 healthy vs root_crack 上分歧 → `review`；
   - P 预测 wear 且校准置信度高 → 可 `accept`；
   - P 预测 broken 但独立 wear 分数高 → `review` 或按 023 的二判别 override；
   - `physical_invalid` 或 `shift_high` → `review`。

验收门相应调整：

1. 80% 自动接受率下，接受集错误率 ≤10%；
2. healthy 复核率 ≥80%，或 healthy 文件级 2/2；
3. wear 复核率 ≥80%；
4. 记录级 AURC 优于“校准 max-p 阈值”；
5. 理由码覆盖 ≥90% 的 review 记录。

如果 023 的 healthy 专项能把 healthy 文件级做到 2/2，022 的 healthy 复核率可以下调到 50%；否则 healthy 默认全部 review，不强行自动诊断。

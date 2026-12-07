# 023 设计文档：healthy 专项与 300 窗口路由确认

> 状态：设计阶段，尚未实现。
> 上游：021 类条件路由 OOD 81.7%、8/10 文件、磨损 66.7%；但 P 对 healthy 0/48、W 对 healthy 22/48，healthy 文件级仍错；P 的 16/48 磨损窗口被判成 broken。
> 本文档回答：**路由剩下的两个瓶颈——healthy 与 wear→broken——能不能用可观察证据修掉；以及 021 的 24 窗口结论在 300 窗口/文件上是否成立。**

---

## 0. 一句话

023 不是再换融合器，而是做两件事：**把 021 的路由扩到 300 窗口/文件做确认**，并**给 healthy 单独一路证据**（per-file 归一化 / 单类分数 / 019 少样本适配，三选一先做最便宜的）；顺带用 P 的 wear 100% 精确率做锚点，修 wear→broken 的 16 个窗口。

---

## 1. 第一性原理约束

| 约束 | 事实 | 对设计的含义 |
|---|---|---|
| healthy 不是阶次故障类 | 3.125 阶是齿面局部故障的观测量；healthy 没有对应阶次原型 | P 的 healthy→root_crack 是类别原型/尺度问题，不是转速问题；020 救不了 |
| 有效样本量 | 源域 healthy 4 文件 × 300 窗口；目标 healthy 2 文件 | 单类模型必须低容量；报告文件级，不把窗口当独立样本 |
| 24 vs 300 窗口 | 021 的 P 特征每文件只有 24 个（016 抽样） | 24 窗口的 81.7% 需要扩到 300 确认；否则文件级结论不稳 |
| 目标标签 | 019 使用目标工况标签；021/023 的零样本部分不使用 | healthy 适配必须单独标“部署模式”，不与零样本混报 |
| 35 Hz 只用一次 | 30/35 Hz 文件此前都被查看过 | 30 Hz 设计，35 Hz 只做确认；看到 35 Hz 后不再调规则 |
| wear 精确率锚点 | P 的 wear 预测 OOD 精确率 32/32 = 100% | “P 说 wear”是安全信号；wear→broken 是召回问题，不是精确率问题 |
| 代价不对称 | healthy 误报会造成停机；磨损漏检代价更高 | healthy 修不好时，022 全量复核是可接受的工程结果 |

---

## 2. 可证伪假设

- **H1（300 窗口确认）**：021 的 `P_fault3` 路由在 300 窗口/文件上仍满足 OOD 文件级 ≥8/10、窗口 ≥80%、磨损 ≥50%；30/35 两个速度方向一致。
- **H2（per-file 归一化）**：对每个文件的 60 维特征做 median/IQR 归一化后，P 的 healthy→root_crack 至少下降 50%，healthy 窗口准确率 ≥60%。
- **H3（healthy 单类）**：源域 healthy 拟合的 Mahalanobis/单类分数对 OOD healthy vs 其他类的 AUROC ≥0.80；用 q95 做 veto 时 healthy 精确率 ≥90%。
- **H4（wear vs broken）**：在 P 判 broken 的窗口上，wear-vs-broken 二判别把磨损召回从 66.7% 提到 ≥80%，精确率 ≥95%，对真实 broken 的伤害 ≤2 个窗口。
- **H5（019 适配）**：用目标 20/25 Hz 各 1 条 healthy 文件做少样本适配，35 Hz healthy 文件级 2/2；源域 OOF 下降 ≤1pp。仅作为部署模式。
- **H6（组合）**：路由 + healthy veto + wear override 后，OOD 窗口 ≥85%、文件 ≥9/10、磨损 ≥80%。

任一假设失败，按第 7 节回退；不把失败模块硬塞进 022。

---

## 3. 数据协议

沿用 40 文件协议：

| 划分 | 文件 | 用途 |
|---|---:|---|
| `train` | 工况 1、20/25/30/35 Hz，五类各 1 条，共 20 | 训练 P、单类、二判别 |
| `calib` | 工况 2、20 Hz，五类各 1 条，共 5 | 温度、阈值、选轮次 |
| `test` | 工况 2、25 Hz，五类各 1 条，共 5 | 最终测试 |
| `test_ood` | 工况 2、30/35 Hz，五类各 1 条，共 10 | 30 Hz 设计、35 Hz 确认 |

规则：

1. 每文件 300 个窗口，窗口长度/步长与 007 一致（4096/2048）；
2. 物理特征用 8 转上下文，中心与 007 窗口对齐；用 `window_sha256` 校验；
3. 所有训练/阈值只用源域 train 和 calib；test/OOD 只评分；
4. 35 Hz 在规则冻结后才看；看到后不再改路由、阈值、特征；
5. 019 适配单独标记“使用目标标签”，不做零样本结论。

---

## 4. 方法设计

### 4.1 E1：300 窗口特征提取

```
输入：data/wt_split/{split}/{class}/*.MAT
每个 007 窗口中心 → 取 8 转上下文（REVOLUTIONS=8，256 点/转）
调用 012/physical.py 的 physical_features（ch0/ch1）
输出：023/outputs/features_300/{split}.csv
列：sample_id, window_sha256, file, class, condition, speed, y_true,
    ch0_* / ch1_*（各 30 维，共 60 维）
```

- 复用 016/extract.py 的对齐逻辑，只把每文件 24 个抽样改成 300 个；
- 校验：`sample_id` 与 007 `feature_cache` 一致、SHA256 一致、无重复；
- I/O：40 文件约 19 GB，单条约 466 MB；按块读取，不要一次性载入；
- 缓存：60 维 × 300 × 40 ≈ 72 万浮点，文件很小；
- 失败条件：任何文件窗口数 ≠300、任何 SHA256 不匹配 → 停止，不进入 E2。

### 4.2 E2：300 窗口路由确认

- 用 E1 的 60 维特征训练 P1（60→32→16→5，013 结构）；
- 源域四速度留出构造 OOF，calib 选轮次/温度；
- W 使用 007 的 300 窗口 logits；
- 路由保持 021 的 `P_fault3`，不重新选类；
- 评估 24 vs 300 窗口的差异，报告文件级、窗口级、每速度。

### 4.3 E3：healthy 专项（三选一，按成本排序）

**E3a：per-file 归一化（先做，最便宜）**

```
对每个文件的 300 个窗口，逐特征：
  x' = (x - median_file) / IQR_file
源域训练时也做同样归一化（用源文件自己的统计量）
目标推理时只用目标文件自身统计量，不使用标签
```

- 目的：去掉文件级幅值/能量偏移，让 P 不再把 healthy 吸到 root_crack；
- 对照：global 标准化（016 的做法）vs per-file 归一化；
- 验收：H2。

**E3b：healthy 单类分数（次选）**

```
源域 healthy 4 文件 × 300 窗口 → μ_h, Σ_h（收缩协方差）
score(x) = Mahalanobis(x; μ_h, Σ_h)
```

- 不用故障标签，只拟合 healthy；
- OOD 上用 AUROC(healthy vs 其他) 评价；
- veto 规则：`score > q95(train healthy)` 且 P 预测 root_crack → 改判 healthy 或 review；
- 风险：源域 healthy 只有 4 文件，协方差估计方差大；用 shrinkage + 文件级 bootstrap。

**E3c：019 少样本适配（部署模式）**

- 目标 20/25 Hz 各 1 条 healthy + 源域回放，微调 P 的分类头或 W 的头部；
- 35 Hz healthy 只做最终评分；
- 明确标记“使用目标标签”，不与零样本 H2/H3 混报；
- 验收：H5。

### 4.4 E4：wear vs broken 二判别

```
训练集：源域 OOF 的 wear vs broken 窗口（8 转 60 维）
模型：标准化 + 逻辑回归（或 60→16→1 的小 MLP）
应用：只对 P 预测为 broken 的窗口打分
      if wear_score > τ: override to wear
```

- P 的 wear 预测精确率 100%，所以“P 说 wear”可以直接信；二判别只处理“P 说 broken”的 70 个窗口，其中 16 个是 wear；
- 阈值 τ 在源域 OOF 上选，calib 只确认；
- 验收：H4；对真实 broken 的伤害 ≤2 窗口；
- 风险：源域 wear/broken 近满分，二判别可能学不到 OOD 偏移；用 per-file 归一化后的特征再试。

### 4.5 E5：组合与 022 对接

```
if score_healthy > q95 and pred_P == root_crack: healthy (or review)
elif pred_P == broken and wear_score > τ: wear
else: 021 的 P_fault3 路由
```

- 重新评估 OOD/test；报告每文件 fix/harm；
- 把 `healthy_score`、`wear_score`、`route`、`selected_branch` 传给 022；
- 验收：H6。

---

## 5. 评价与验收门

| 假设 | 指标 | 通过条件 |
|---|---|---|
| H1 | OOD 文件/窗口/磨损 | ≥8/10 文件，≥80% 窗口，≥50% 磨损；test ≥80% |
| H2 | healthy 窗口/文件 | ≥60% 窗口，2/2 文件；其他类下降 ≤2pp |
| H3 | 单类 AUROC / veto 精确率 | AUROC ≥0.80；healthy 精确率 ≥90% |
| H4 | wear 召回/精确率/伤害 | ≥80% / ≥95% / ≤2 broken 窗口 |
| H5 | healthy 文件/源域 OOF | 2/2；源域 OOF 下降 ≤1pp |
| H6 | OOD 组合 | ≥85% 窗口，≥9/10 文件，≥80% 磨损 |

所有指标附文件级 bootstrap 95% CI；窗口数不作为独立样本数。

---

## 6. 代码边界

```
023/
  extract_300.py       300 窗口 8 转特征提取 + SHA256 对齐
  route_eval.py        复用 021/routing.py，24 vs 300 对照
  healthy.py           per-file 归一化、Mahalanobis 单类、019 适配
  wear_broken.py       wear vs broken 二判别
  evaluate.py          文件级指标、bootstrap、per_file、fix/harm
  config.json          P 路径、阈值、验收门、模式（zero-shot/adapted）
  tests/
    test_extract_alignment.py
    test_normalization.py
    test_oneclass.py
    test_route_eval.py
  outputs/
    features_300/{split}.csv
    <run>/comparison.csv
    <run>/per_file.csv
    <run>/healthy_report.json
    <run>/protocol.json
```

- 不修改 021/022 的已有输出；所有新结果写 `023/outputs/<fresh_run>/`；
- `protocol.json` 必须记录：是否使用目标标签、35 Hz 是否已被查看、路由/阈值是否在 35 Hz 上调过（必须为 false）；
- 复用 `021/routing.py` 的路由函数，避免两套规则漂移。

---

## 7. 风险与回退

| 风险 | 表现 | 回退 |
|---|---|---|
| 300 窗口提取 I/O 慢 | 40 文件读不完 | 先做 10 个关键文件（30/35 各 5）验证；再全量 |
| 24 窗口结论在 300 上不成立 | 文件级掉到 <8/10 | 以 300 为准；回到 021 重新评估 |
| per-file 归一化破坏类别信息 | 其他类掉点 | 只对 P 的 healthy 分数做归一化，不改 P 分类器 |
| 单类分数方差大 | AUROC CI 很宽 | 只用做 review 证据，不做自动改判 |
| wear 二判别过拟合 | OOD 伤害 broken | 保持“P 说 wear 直接信”，二判别只做 review 提示 |
| healthy 无法修复 | 两个健康文件仍错 | 022 对 healthy 全量 review；这是可接受的工程结果 |
| 35 Hz 被反复看 | 不可称确认 | 只评一次；后续换新文件 |

---

## 8. 实施步骤

1. E1：`extract_300.py` + 单测 + 10 文件试点（1–2 天）。
2. E2：300 窗口路由确认（0.5 天）。
3. E3a：per-file 归一化对照（0.5 天）。
4. E3b：healthy 单类（0.5–1 天）。
5. E4：wear vs broken 二判别（1 天）。
6. E3c：019 适配（1 天，可选/并行）。
7. E5：组合 + 报告（0.5 天）。

总计约 4–5 天；E1 的 I/O 是主要瓶颈。

---

## 9. 对总目标的贡献

- 把 021 的 24 窗口正结果扩成 300 窗口证据，解决“文件级结论不稳”。
- healthy 是路由后最大的剩余错误；023 要么修好它，要么证明“只能复核”，两者都能让 022 的决策边界更诚实。
- 给 022 提供 `healthy_score`、`wear_score`、`route`、`selected_branch`，让 Agent 的“请求人工”有类条件理由。
- 给竞赛一个完整故事：**不是所有类都能自动诊断；模型知道哪些类可以信、哪些类必须请人。**

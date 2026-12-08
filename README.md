# WindGear · 风电齿轮箱不确定性感知诊断

答辩展示前端：[启动说明](showcase/README.md)。Windows 可双击根目录的 `启动_Windows.bat`；在线诊断使用打包的 002 阶段 M5 权重，021 跨工况路由展示为离线实验结果。

## 实验阶段导航

- [001：基础分类与可信度实验](001/README.md)
- [002：CAResNet-UD 与波形重建](002/README.md)
- [003：分阶段训练](003/README.md)
- [004：直接特征修正分类](004/README.md)
- [005：类别条件的特征域对齐规划](005/README.md)
- [006：类别边界与可信决策联合优化规划](006/README.md)
- [007–017：最新物理证据、不确定性门控与可信度路线](RESEARCH_ROADMAP.md)
- [014：已训练的门控和外部检验](014/README.md)
- [015：新工件物理参数映射](015/README.md)
- [016：最终可信度校准](016/README.md)
- [017：独立工件验证协议](017/README.md)
- [018：三频带完整阶次证据](018/README.md)
- [019：目标工况少样本适配](019/README.md)
- [019–023：下一阶段设计路线与验收门](PLAN_019_022.md)
- [020：转速估计与阶次跟踪](020/README.md)
- [021：物理引导双分支与 OOF 可靠性融合](021/README.md)
- [022：记录级不确定性与 Agent 决策接口](022/README.md)
- [023：healthy 专项与 300 窗口路由确认](023/README.md)

根目录 `windgear/`、`scripts/`、`configs/` 保持可运行的共享代码。原始数据及历史大体量归档不纳入 Git；014 的小型最佳门控权重和可复核结果已单独纳入 Git。正式指标应由各阶段独立 Test/OOD 输出核对。下文部分早期进度记录属于历史状态，最新结论以 [研究路线](RESEARCH_ROADMAP.md) 为准。

> 二期更新：已加入五分类 CAResNet-UD 的 M1-M5、四尺度 FEM、嵌套双重
> 不确定性采样、特征门控、联合损失、完整结果导出和双约束拒识策略。
> 运行与消融口径见 [`CARESNET_UD_GUIDE.md`](CARESNET_UD_GUIDE.md)。

本仓库实现项目技术路线中的**模型改造与训练**部分：

```
振动信号 → 切窗 → CAResNet 特征 F
        → 双重不确定性 + 四尺度 FEM → 不确定性特征门控 → 五分类 logits
        → Temperature Scaling → 阈值决策（可信诊断 / 人工复核）
        → 校准、错误识别与风险—覆盖率评价
```

重点不是把准确率刷高，而是回答工程问题：**模型什么时候可以信，什么时候不该直接信。**

---

## 1. 当前进度（重要）

| 内容 | 状态 |
|---|---|
| CNN1D / ResNet1D / CAResNet（PyTorch） | ✅ 完成，含单元测试 |
| 温度缩放 / 预测熵 / MSP / Margin / Energy | ✅ 完成 |
| 阈值决策（覆盖率 / 风险上界两种模式） | ✅ 完成 |
| ECE / NLL / Brier / AUROC / AUPRC / AURC / 风险—覆盖率 | ✅ 完成 |
| 多模型 × 多种子训练与汇总 | ✅ 完成 |
| 校准方法扩展（ECE 温度 / 逐类偏置 BCTS） | ✅ 完成，见第 6 节 |
| 认知不确定性（MC Dropout / 3-seed 集成） | ✅ 完成（分析结论：集成更可靠） |
| 门控聚合与窗口平滑 | ✅ 完成（平滑建议默认开启） |
| 门控迭代精修器（GRU） | ✅ 原型完成，跨工况变差 → 仅作实验模块 |
| 真实 WT-Planetary 数据 | ✅ 当前本机已有 30 条原文件；不同工件 ID 数据尚无 |
| 端到端验证 | ✅ 仿真数据 + 真实数据（WT-Planetary）均已跑通 |
| 完整实验（3 模型 × 3 种子 + 跨工况） | ✅ `outputs/synthetic_demo/`，汇总见第 4 节 |
| 真实数据（WT-Planetary） | ✅ 链路验证：二分类 8 文件、五分类 20/40 文件（含跨工况），见第 4.1/4.2 节 |
| Streamlit 平台 | ✅ 基础版（`app.py`，启动见第 9 节） |

WT-Planetary 的 40 个 `.MAT` 全部是 Git-LFS 大文件，单个约 466 MB、总计约 19 GB。
本机实测 GitHub media 下载速度 < 0.5 MB/s，一次性拉取不现实，因此：

* 所有**数据读取、质量检测、切窗、划分、训练、校准、评价**代码都按真实数据的
  目录结构编写，拿到数据后不需要改代码；
* 在真实数据到位之前，用 `windgear/data/synthetic.py` 生成**物理机理一致**的
  仿真数据，把整条链路和评价体系验证完毕。

---

## 2. 目录结构

```
windgear/
  config.py           配置（JSON）加载、随机种子、设备
  util.py             日志（Windows 中文不乱码）
  data/
    mat_io.py         .MAT/.npy/.csv 读取（自动识别变量、通道）
    quality.py        批量质量检测 → manifest / quality_report / invalid_samples
    windowing.py      切窗（可选重叠、逐窗标准化）
    dataset.py        目录扫描、按文件划分、缓存、DataLoader、增强
    synthetic.py      WT-Planetary 风格仿真数据生成
  models/
    cnn1d.py          基础对照
    resnet1d.py       残差对照
    caresnet.py       CAResNet（逐层对照官方 TF 实现）
  uncertainty/
    scores.py         概率 / 熵 / MSP / Margin / Energy（统一"越大越不确定"）
    temperature.py    温度缩放（LBFGS 最小化校准集 NLL）
    calibration.py    NLL 温度 / ECE 温度 / 逐类偏置 BCTS（论文启发）
    epistemic.py      MC Dropout 与深度集成的熵分解（aleatoric/epistemic）
    decision.py       阈值选择（覆盖率 / 风险上界）与接受-复核
    metrics.py        ECE / MCE / NLL / Brier / AUROC / AUPRC / AURC / 风险—覆盖率
    evaluator.py      校准集拟合 + 测试集/跨工况集评估
  train.py            训练（AMP、余弦学习率、早停、最佳权重）
  experiment.py       多模型 × 多种子编排、落盘、汇总
  plotting.py         可靠性图、风险—覆盖率、熵分布、混淆矩阵
  service.py          统一推理接口 DiagnosisService（支持门控聚合/平滑）
  refiner.py          门控迭代精修器（GRU，实验模块）
configs/
  synthetic.json      仿真数据配置（默认）
  wt_planetary.json   真实数据五分类配置
  wt_binary.json      真实数据二分类（先跑通链路用）
  wt_5class.json      真实数据五分类（工况 1，20 个文件）
  wt_split_5class.json 真实数据五分类（全量 40 文件，工况/转速留出）
scripts/
  make_synthetic.py   生成仿真数据
  download_wt.py      真实数据单线程断点续传下载（含 LFS sha256 校验）
  download_wt_parallel.py  8 线程 + 代理前缀下载（实测 6-10 MB/s）
  check_data.py       真实数据目录/文件结构体检
  run_experiment.py   一键训练 + 校准 + 评估
  aggregate.py        从 metrics.json 重建汇总（不重训）
  analyze_paper_ideas.py  校准方法对比 + 认知不确定性（论文启示）
  analyze_gating.py       门控聚合/平滑实验
  train_refiner.py        训练门控迭代精修器（实验）
  diagnose.py         单文件诊断（调用统一接口）
  run_app.py          启动 Streamlit 平台
  make_speed_split.py 真实数据划分（cond1-flat / speed-holdout 硬链接）
app.py                Streamlit 诊断平台
tests/test_core.py    25 个单元测试
data/                 数据（synthetic 已生成；wt_planetary 待下载）
outputs/              实验输出（模型、指标、图）
reports/              分析报告（uncertainty_report.md、paper_inspired_improvements.md、figures/）
```

---

## 3. 快速开始

```bash
# 0) 依赖：torch>=2.1, numpy, scipy, pandas, scikit-learn, matplotlib, requests, tqdm
pip install -r requirements.txt

# 1) 生成仿真数据（约 1 分钟，~300 MB）
python scripts/make_synthetic.py --out data/synthetic --difficulty 0.55 --force

# 2) 训练 + 校准 + 评估（3 模型 × 3 种子，约 15 分钟 / RTX 4050）
python scripts/run_experiment.py --config configs/synthetic.json \
    --models cnn1d resnet1d caresnet --seeds 0 1 2 --exp synthetic_demo

# 3) 查看结果
outputs/synthetic_demo/summary.md
outputs/synthetic_demo/fig_model_comparison.png

# 4) 单文件诊断（自动读取该实验的温度与阈值；可选门控聚合 + 平滑）
python scripts/diagnose.py \
    --ckpt outputs/synthetic_demo/caresnet/seed0/best.pt \
    --run outputs/synthetic_demo/caresnet/seed0 \
    --file data/synthetic/test/wear/wear_c1_s25_r00.npy \
    --aggregation gate --smooth

# 5) 论文启发分析：校准方法对比 + 认知不确定性（约 6 分钟）
python scripts/analyze_paper_ideas.py --exp outputs/synthetic_demo --mc-samples 20
python scripts/analyze_gating.py --exp outputs/synthetic_demo

# 6) 单元测试
python -m pytest tests -q
```

常用覆盖参数：

```bash
--set train.epochs=40 train.batch_size=64 data.window_length=2048 \
      uncertainty.threshold.mode=risk uncertainty.threshold.target_risk=0.05
```

---

## 4. 阶段结果（仿真数据，3 模型 × 3 种子）

完整分析见 [`reports/uncertainty_report.md`](reports/uncertainty_report.md)，原始数据见
`outputs/synthetic_demo/`。

| 模型 | 域内准确率 | ECE (V0→V2) | AURC | AUROC(err) | 自动接受率 | 接受集错误率 | 跨工况准确率 |
|---|---|---|---|---|---|---|---|
| CNN1D | 90.0% | 3.97% → 3.37% | 0.0171 | 0.894 | 74.8% | 2.31% | 66.6% |
| ResNet1D | 96.8% | 1.90% → 2.66% | 0.0033 | 0.917 | 72.7% | 0.12% | 66.2% |
| CAResNet | 95.2% | 2.73% → 2.27% | 0.0068 | 0.904 | 79.1% | 0.76% | 78.6% |

要点：

* 温度缩放不改变准确率；本任务上模型本身已较校准，ECE 收益有限（7/9 次下降），
  稳定可复现的是**错误排序能力**（AUROC 0.89–0.92）与 NLL（6/9 次下降）；
* 熵能有效挑出错误样本（AUROC 0.89–0.92），拒识高熵样本后错误率下降 4–26 倍；
* 跨工况（20/25 → 35 r/s）准确率降到 66%–79%，**域内阈值不能直接迁移**
  （实际接受率跌到 41%–69%），这是后续要解决的核心问题。

> 以上均为仿真数据结果，仅用于验证方法链路，不能作为实验结论。

### 4.1 真实数据冒烟测试（WT-Planetary，二分类，8 个文件）

已下载 `healthy / broken` × 工况 1/2 × 转速 20/25 共 8 个文件（每个 441–466 MB，
318 s @ 48 kHz，4 通道，取 ch0 振动）。**按文件划分**：工况 1 训练，工况 2 测试，
所以下表是"未见工况"的结果，不是同分布自测。

| 模型 | 测试准确率（3 seed 均值） | ECE (V0→V2) | AURC | 自动接受率 | 接受集错误率 |
|---|---|---|---|---|---|
| CNN1D | **99.67% ± 0.38** | 8.73% → 2.15% | 0.0000 | 96.7% | 0.00% |
| CAResNet | 96.38% ± 2.06 | 3.43% → 5.94% | 0.0035 | 90.9% | 1.38% |
| ResNet1D | 92.29% ± 8.25 | 4.21% → 8.19% | 0.0157 | 83.5% | 2.20% |

要点：

* 真实数据上"正常 vs 断齿"非常好分，窗口级准确率 92%–100%，**任务的难点不在这里**；
* 温度缩放在这里**不一定降 ECE**（CAResNet / ResNet1D 反而升高）：这两个测试记录
  的准确率高于校准集，温度是按校准集拟合的，方向被"校准集更难"带偏——这正好说明
  **校准集必须与测试同分布**，也是真实数据上要单独校准记录级分数（P3）的理由；
* 测试集只有 2 个文件（800 个窗口），窗口之间高度相关，**置信区间很宽**，
  这些数字只能当"链路跑通"的证据，不能当结论。


### 4.2 真实数据五分类：跨转速（20 文件，2 seed 均值）

只用工况 1 的 5 类 × 4 转速（每类 4 个文件），按类别 6:2:2 划分文件；
随机划分的结果是 test 落在 **30/35 r/s**（训练集基本只有 20/25 r/s），
所以这组数字是"跨转速泛化"，不是同分布精度。

| 模型 | 准确率 | ECE (V0→V2) | NLL (V0→V2) | AURC | 自动接受率 |
|---|---|---|---|---|---|
| CNN1D | **70.43% ± 7.87** | 12.28% → 13.73% | 0.66 → 0.71 | 0.1220 | 62.5% |
| CAResNet | 64.60% ± 9.43 | **32.04% → 16.46%** | 1.42 → 0.98 | 0.1863 | 4.7% |
| ResNet1D | 63.40% ± 3.96 | **27.48% → 13.63%** | 1.52 → 0.87 | 0.2092 | 25.2% |

**这是整份工作里最有价值的一组对比**：

* 模型几乎全对时（二分类 92%–100%），温度缩放对 ECE 可降可升；
* 模型错得多且严重过度自信时（五分类 ECE 0.32），温度缩放把 ECE 砍掉约一半，
  NLL 明显下降 —— **校准的价值取决于"模型是否经常错"**；
* CAResNet 自动接受率只剩 4.7%：risk 模式阈值在"模型很差"时会退化成几乎全拒，
  工程上要改成"目标覆盖率 + 风险上限"双约束。

### 4.3 真实数据五分类：跨工况（全量 40 文件，3 seed 均值）

工况 1 的 20 个文件全部用于训练，工况 2 的 20 个文件按转速拆成
calib（20 r/s）/ test（25 r/s）/ test_ood（30、35 r/s），
训练集**完全没有**工况 2 数据。`scripts/make_speed_split.py --mode speed-holdout` 建树。

| 模型 | 测试准确率 | ECE (V0→V2) | NLL (V0→V2) | AURC | 自动接受率 | OOD 准确率 | OOD ECE (V0→V2) |
|---|---|---|---|---|---|---|---|
| CNN1D | **55.71% ± 8.60** | 25.74% → **8.71%** | 2.40 → 1.30 | 0.3239 | 3.6% | 54.69% | 27.00% → 13.30% |
| CAResNet | 50.62% ± 6.09 | **40.30% → 9.61%** | 3.84 → 1.37 | 0.3347 | 13.2% | 48.80% | **42.78% → 8.78%** |
| ResNet1D | 52.53% ± 1.10 | 34.59% → **7.80%** | 3.17 → 1.29 | 0.3451 | 1.3% | 47.38% | 39.71% → 12.09% |

* **"跨工况"比"跨转速"难得多**：五分类从 58%–76% 掉到 50%–56%，训练集 val 97%–99%，
  到工况 2 就崩 —— 模型学到的是工况特征。直接证据是同一类同一转速下，
  工况 1/2 的振动通道频谱完全不同（healthy 主峰 12.0 kHz / 峭度 12.8 vs 1.09 kHz / 3.5）；
* **校准收益最大的一组**：ECE 0.26–0.40 → 0.08–0.10（相对降 70%–80%），NLL 降到 ~1.3，
  学到的 T = 3.7–6.1，说明原始置信度虚高；
* **接受率 1%–13%**：模型在这个工况下不可信，不确定性链路如实地报告了这一点。
  当前模型**不能跨工况部署**，需要领域自适应（按工况归一化 / 条件对抗 / 工况作为输入）；
* **逐类看**：`missing_tooth` 83%–89%、`root_crack` 78%–97% 基本可用，
  `healthy` 43%–62%、`broken` 31%–39% 已经很差，`wear` **0%**（全部被判成 `missing_tooth`）。
  原因是工况 2 的磨损从"平滑高幅值"（峭度 3.4）演化成了"强冲击"（包络峭度 11.4），
  在特征空间里更接近 `missing_tooth` —— 既是域偏移，也是故障演化。

完整分析（数据事实、通道判断、划分、局限）见
[`reports/real_data_smoke_test.md`](reports/real_data_smoke_test.md)。

---

## 5. 方法说明

### 5.1 数据划分（防泄漏）

窗口不能先切再随机分。本项目的做法是：

1. **flat 模式（真实数据）**：按"原始记录文件"整文件划分 train/calib/test（默认 6:2:2，
   且保证每个类别在三个集合中都有文件）；同一文件切出的所有窗口只属于一个集合。
2. **presplit 模式（仿真数据）**：目录本身已按 split/类别 分好，训练/校准/测试
   来自不同采集段。
3. **验证集**：从训练集里按"文件组"再切 15%，只用于早停和选模型；校准集
   完全独立，只用于温度缩放和阈值选择。

> 这是本项目最重要的一条实验纪律：校准集必须独立，否则 ECE 和阈值都会虚高。

### 5.2 不确定性改造

**不改网络主体，只在输出端增加一层可复用的后处理**：

| 版本 | 输出 | 作用 |
|---|---|---|
| V0 | 原始 logits → softmax → MSP/熵 | 基线 |
| V1 | logits / T → softmax | 概率校准（不改变预测类别） |
| V2 | V1 的概率 → 预测熵 → 阈值决策 | 核心方法 |

* 温度 `T` 在独立校准集上用 LBFGS 最小化 NLL 拟合；
* 不确定性分数统一为"越大越不确定"：`entropy`、`1-MSP`、`1-margin`、`-energy`；
* 阈值两种选法：
  * `coverage`：按目标覆盖率取分位数（保证接受比例可控）；
  * `risk`：在"接受集风险上界 ≤ 目标风险"下最大化覆盖率（二项分布正态近似，保守）。

### 5.3 评价指标

| 指标 | 回答的问题 |
|---|---|
| Accuracy / Macro-F1 | 分类本身好不好 |
| ECE / MCE / NLL / Brier | 概率是否可信 |
| AUROC(err) / AUPRC(err) | 不确定性能不能把错误样本排到前面 |
| AURC | 整体风险—覆盖率表现 |
| risk@80% / selective risk | 只接受 80% 样本时，剩下的错多少 |

**只报告准确率是没有意义的**：温度缩放几乎不改变准确率，它改变的是概率质量；
真正要证明的是"拒绝高风险样本后，自动诊断的剩余错误率显著下降"。

---

## 6. 论文启示与已落地的优化

参考两篇文献：

* **UDNet**（TNSRE 2023）：不确定性拆成 aleatoric + epistemic，并用不确定性做门控融合与人工推迟；
* **Bayesian DPA-TISR**（Nat. Biotechnol. 2026）：贝叶斯置信度 + **直接最小化 ECE** 的校准。

据此新增并验证了四项（详细数据见 [`reports/paper_inspired_improvements.md`](reports/paper_inspired_improvements.md)）：

| 优化 | 做法 | 实测效果 | 是否默认开启 |
|---|---|---|---|
| 校准方法可选 | 新增 `temperature_ece`、`bcts`、`bcts_ece`（逐类偏置） | CAResNet ECE 0.0273→0.0171；但 CNN1D 变差，需按模型选 | 否（默认 `temperature`） |
| 认知不确定性 | MC Dropout 与 3-seed 集成的熵分解 | 集成对 OOD 检测略好（AUROC +0.03~0.05）；**熵检测工况漂移整体只有 0.60–0.75，不可靠** | 分析用 |
| 门控聚合/平滑 | `aggregation="gate"`、`smooth_windows=True`（默认） | 窗口级平滑 6/6 场景为正（域内 +0.6~1.2 点，跨工况 +0.7~1.5 点） | 平滑默认开启，gate 默认关闭 |
| 门控迭代精修器 | 双向 GRU 在窗口序列上修正 logits（熵门控 + 零初始化残差） | 域内 +0.4~1.1 点；**跨工况 −1.5~−1.9 点** | 否（实验模块 `scripts/train_refiner.py`） |

两个反直觉但重要的结论：

1. **ECE 最优 ≠ 校准最好**：校准集只有 1920 个窗口时，直接优化 ECE 会过拟合；
   模型本身已校准时（ResNet1D ECE 0.019）任何后处理都难有增益。
2. **置信度不能当工况漂移检测器**：35 r/s 的 OOD 检测 AUROC 只有 0.60–0.75，
   工程上应在输入端做转速/频谱漂移检测，而不是指望熵报警。

---

## 7. CAResNet 复现说明

官方仓库：<https://github.com/MR-ach/CAResNet>（TensorFlow 2.6.2）。
逐层对照见 `windgear/models/caresnet.py` 的模块 docstring。三个容易踩的坑：

1. **残差是通道拼接**（`Concatenate`），不是相加，因此每过一个 block 通道数增加；
2. **ECA 用 ReLU**，不是 ECA-Net 论文的 Sigmoid；
3. 官方 `InstanceNormalization(axis=-1)` 实际是**跨通道归一化**（等价于对 `[B,T,C]`
   做 LayerNorm），不是 `InstanceNorm1d`。

另外修正了官方代码的一个 bug：`Dense(..., activation='softmax')` 配
`CategoricalCrossentropy(from_logits=True)` 会二次 softmax，使概率被压平、温度缩放失效。
本实现输出 logits，softmax 只在不确定性模块显式执行。

训练细节：官方 Adam 学习率 `2e-4`。这个学习率对 CAResNet 的跨通道归一化很敏感，
用 `1e-3` 会直接塌到随机猜测（已复现），因此配置里用 `lr_overrides` 单独设置。

---

## 8. 接入真实 WT-Planetary 数据

数据来源：<https://github.com/Liudd-BJUT/WT-planetary-gearbox-dataset>
结构：`{healthy,broken,missing_tooth,root_crack,wear}/{1,2}/{N,B,M,R,W}{1,2}_{20,25,30,35}.MAT`

```bash
# 先确认网络与磁盘（约 19 GB）
python scripts/download_wt.py --list

# 建议先下 8 个文件验证链路（约 3.7 GB）
python scripts/download_wt_parallel.py --classes healthy broken --speeds 20 25

# 检查 .MAT 内部结构（变量名、通道数、时长）
python scripts/check_data.py --root data/wt_planetary --layout flat

# 二分类快速验证（8 个文件）
python scripts/run_experiment.py --config configs/wt_binary.json \
    --models cnn1d resnet1d caresnet --seeds 0 1 2 --exp wt_binary

# 五分类（工况 1 的 20 个文件）：先建扁平树，再训练
python scripts/make_speed_split.py --mode cond1-flat --out data/wt_5class
python scripts/run_experiment.py --config configs/wt_5class.json \
    --models cnn1d resnet1d caresnet --seeds 0 1 --exp wt_5class

# 全量 40 个文件：按工况/转速留出的 presplit 树
python scripts/make_speed_split.py --mode speed-holdout --out data/wt_split
python scripts/run_experiment.py --config configs/wt_split_5class.json \
    --models cnn1d resnet1d caresnet --seeds 0 1 2 --exp wt_split
```

**下载说明（重要）**：本机直连 `media.githubusercontent.com` 只有 ~0.2 MB/s，
且会间歇性完全不可达；`download_wt_parallel.py` 用 **8 线程分块 + GitHub 代理前缀**
（默认 `gh-proxy.com → ghfast.top → ghproxy.net → 直连`，可用 `--prefixes` 覆盖），
实测 6–10 MB/s，并且仍然用 raw 上的 LFS pointer 做 sha256 校验。
`download_wt.py` 是单线程版本，网络好时也能用。

**实测数据结构**（`healthy/1/N1_20.MAT`，共 15,269,888 点 ≈ 318 s @ 48 kHz，4 通道）：

| 通道 | 标准差 | 峭度 | 主要频率 | 判断 |
|---|---|---|---|---|
| ch0 | 20.3 | 11.6 | ~12 kHz 共振带 | 振动（冲击明显，**主用**） |
| ch1 | 5.7 | 4.2 | 873 Hz / 12 kHz | 振动（第二测点） |
| ch2 | 3858 | 3.4 | 20 / 40 / 60 Hz | 转速/扭矩类（20 Hz = 20 r/s，与文件名吻合） |
| ch3 | 0.32 | 129 | 50 Hz 脉冲 | 键相/触发（每转脉冲） |

因此配置里用 `data.channels: [0]`；要做双通道就把 `model.in_channels` 和
`data.channels` 同时改成 `[0, 1]`。**不要把 ch2/ch3 当振动通道喂进模型**：
它们分别是大尺度转速信号和脉冲串，逐窗标准化后会变成纯噪声。

---

## 9. 诊断平台（Streamlit）

```bash
python scripts/run_app.py            # http://localhost:8501
python scripts/run_app.py --port 8600
```

页面分三块：

1. **单文件诊断**：选择示例记录或上传 `.npy / .mat / .csv` → 波形 → 诊断结论、
   概率分布、记录级熵、可信/复核判断、逐窗口明细与概率热力图，可导出 JSON；
2. **批量与指标**：查看当前检查点对应实验的 `test / test_ood` 指标（V0 vs V2）、
   可靠性图、风险—覆盖率曲线、多模型对比表；
3. **方法说明**：口径、限制与"熵不能检测工况漂移"等注意事项。

侧边栏可切换模型检查点，并覆盖温度 `T`、阈值 `τ`、聚合方式与平滑开关。
新训练的实验（如 `outputs/wt_real/.../best.pt`）会自动出现在下拉框中。

依赖装在仓库内的 `.pylibs/`（用 `uv` 安装，绕开 pip 的临时目录权限问题）：
`python -m uv pip install --target .pylibs streamlit`，`app.py` 会自动把它加入 `sys.path`。

---

## 10. 已知限制

1. **仿真数据不是实验结论**。它的作用是把方法链路和评价体系跑通；所有性能数字
   必须在真实数据上重跑后才能写进论文/答辩材料。
2. 跨工况（未见转速）性能明显下降（仿真中约 65%），这是真实存在的域偏移问题，
   本项目把它作为"不确定性是否有用"的第二个验证场景，而不是掩盖它。
3. MC Dropout 只加在分类头前的单层 dropout 上，认知不确定性估计偏弱；
   3-seed 集成更可靠，但需要多份权重。
4. 记录级阈值沿用窗口级阈值，属于启发式；严格做法是单独校准记录级分数。

---

## 11. 下一步建议

1. 用真实数据（先 8 个文件，再全量）重跑 3 模型 × 3 种子实验，替换报告中的数字；
2. 加入按转速留出的跨工况实验，验证"锐化型校准会放大过度自信"这一结论；
3. 实现异方差分类头（输入相关的偶然不确定性）与 CCR 微调（ECE 目标）；
4. 域外检测：输入端转速估计 + 特征 Mahalanobis 距离，替代"熵报警"；
5. 若要冲方法创新，再考虑 Conformal Prediction 与多模态（振动 + 电流）。

# 实验 003：分阶段训练设计

## 目标

在项目根目录创建独立的 `003/` 实验区，验证当前模型表现不佳是否主要来自联合训练捷径，而不是参数未更新。第一轮不修改 `DiagnosisProtectionGate` 公式，只改变参数初始化来源、冻结范围和训练阶段。

## 隔离边界

- 新增的训练代码、配置、日志、checkpoint、图表和报告全部放在 `003/`。
- 复用父项目 `windgear` 包与 `data/wt_5class`，不复制约 22 GB 数据。
- 不覆盖 `outputs/wt_5class_udnet_final`、`outputs/wt_5class_udnet_laplace` 或旧 CAResNet/CAResNetUD 结果。
- 正式输出目录为 `003/outputs/seed0/`。

## 文件结构

```text
003/
├── README.md
├── config.json
├── train_staged.py
├── evaluate.py
├── tests/
│   └── test_staged_training.py
└── outputs/
```

## 训练阶段

1. **Stage A：公平 CAResNet 基线**
   - 使用与 UDNet 相同的 10 个训练文件和 calib split。
   - 保存 `stage_a_caresnet.pt`，避免用旧实验中仅 5 个训练文件的 CAResNet 作直接比较。

2. **Stage B：UDL 重建预训练**
   - 将 Stage A 的 CAResNet 权重载入新模型并冻结分类器。
   - 仅训练 input/output projection 与 4 层 UDL。
   - 目标是从人工扰动信号恢复原始测量信号，保留真实故障成分。

3. **Stage C：门控训练**
   - 冻结 CAResNet 与 UDL，仅训练 `DiagnosisProtectionGate`。
   - 使用分类损失，使门控学习选择 raw/reconstructed feature。
   - 本阶段不改变门控公式；记录门控均值、标准差、P05/P50/P95。

4. **Stage D：联合微调**
   - 全部解冻。
   - CAResNet 使用较小学习率，UDL/门控使用较大学习率。
   - 以 calib macro-F1 早停，保存最佳完整模型。

## 诊断与成功条件

- 每阶段记录可训练参数名和参数变化范数，证明冻结/更新符合设计。
- 门控不再只看均值，还输出标准差和分位数。
- 最终独立评估 test/OOD accuracy、macro-F1、ECE、NLL、AURC。
- 与公平 Stage A CAResNet 以及现有 Gaussian UDNet 比较。
- 第一轮成功至少要求：Stage D test macro-F1 高于 Stage A，且 OOD macro-F1 不低于 Stage A；若门控仍近似常数，则结论是门控参数化需要进入下一轮修改，而不是继续增加 epoch。

## 非目标

- 本轮不修改门控数学公式。
- 本轮不同时引入 CORAL、对抗域适配或新骨干网络。
- 本轮不使用 test/OOD 选择 checkpoint。

## 方案取舍

- 选择分阶段冻结训练：能够直接检验“参数是否有效更新/是否被分类捷径绕过”。
- 暂不直接改门控公式：否则无法区分收益来自训练方式还是架构变化。
- 不复制完整项目：避免数据重复和代码分叉，只隔离实验资产与结果。

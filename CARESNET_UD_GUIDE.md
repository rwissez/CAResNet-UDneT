# CAResNet-UD 五分类实施说明

## 1. 固定研究口径

- 输入：单通道振动窗口 `[B, 1, 2048]`，步长 1024。
- 类别：`healthy / broken / missing_tooth / root_crack / wear`。
- 划分：按原始记录文件划分，窗口不能跨 train/calib/test。
- 主干：保留 CAResNet 的通道拼接残差、ECA 和跨通道 LayerNorm。
- 目标：同时评价分类性能、概率校准、错误识别能力和风险-覆盖率。
- UDNet 只提供不确定性估计、FEM 和门控思想；本项目不是波形去噪任务。

## 2. 模型接入位置

CAResNet 对 2048 点输入经过 6 次 stride=2 后输出特征图：

```text
F: [B, 192, 32]
```

新增模块全部接在该特征图之后：

```text
F
├─ class-wise Scale Head
├─ Random Channel Mask × M
├─ Aleatoric logits samples × S
└─ four-scale FEM -> E
       ↓
U = H(predictive distribution) / ln(5)
       ↓
F' = (1-U)F + U*E
       ↓
GAP + shared five-class head
```

## 3. 不确定性分离

随机通道 Mask 下标为 `m`，Logits 噪声采样下标为 `s`：

```text
z[m,s] = mean[m] + exp(0.5*logvar[m]) * epsilon[s]
p[m,s] = softmax(z[m,s])
q[m]   = mean_s p[m,s]
p_bar  = mean_m q[m]
U_A    = mean_m H(q[m])
U_E    = H(p_bar) - mean_m H(q[m])
```

这样不会把同一组随机结果重复解释为两种不确定性。模型同时导出 `logvar`，
但不把未校准的方差直接解释成真实错误概率。

## 4. FEM 实现边界

论文明确给出的部分：

- 四个并行分支，池化核/步长为 1、2、3、4；
- Query 和 Key 使用一维卷积投影以捕捉局部趋势；
- Key 和 Value 池化，Query 保持全时间分辨率；
- 四路特征拼接后通过 Bottleneck。

论文未公开完整实现参数。本项目明确采用：

- 4 个注意力头；
- Query/Key 趋势卷积核为 3；
- `1x1 Conv: 4C -> C` 作为 Bottleneck；
- 默认不使用 attention dropout。
- 为稳定从头训练，Bottleneck 近零初始化并使用 `E = F + delta`；这是本项目新增的
  残差稳定化，不是论文声称的原始配置。

这些是分类任务适配参数，不应写成 UDNet 官方参数。

## 5. 消融配置

| 编号 | 命令中的模型名 | 内容 |
|---|---|---|
| M0 | `caresnet` | 原始 CAResNet（Flatten 分类头） |
| M1 | `caresnet_ud_m1` | 数据不确定性头 |
| M2 | `caresnet_ud_m2` | 随机通道 Mask 模型不确定性 |
| M3 | `caresnet_ud_m3` | 双重不确定性 |
| M4 | `caresnet_ud_m4` | M3 + FEM + 固定 0.5 融合 |
| M5 | `caresnet_ud_m5` | M3 + FEM + 不确定性门控 |

M0 使用论文原分类头，而 M1-M5 使用门控后 GAP 分类头。为排除分类头差异，建议额外运行
`caresnet_ud_m0_gap` 作为 head-control；它不替代规定的 M0。

## 6. 一键运行

```bash
python scripts/run_experiment.py \
  --config configs/wt_5class_ud.json \
  --models caresnet caresnet_ud_m0_gap caresnet_ud_m1 caresnet_ud_m2 \
           caresnet_ud_m3 caresnet_ud_m4 caresnet_ud_m5 \
  --seeds 0 1 2 \
  --exp wt_5class_ud
```

正式比较 M0-M5 时使用三个随机种子的均值和标准差；`m0_gap` 只作为附加控制。

## 7. 导出给可靠性/平台负责人

```bash
python scripts/export_ud_predictions.py \
  --checkpoint outputs/wt_5class_ud/caresnet_ud_m5/seed0/best.pt \
  --split test \
  --mc-samples 20 \
  --aleatoric-samples 8 \
  --out outputs/wt_5class_ud/m5_seed0_test
```

输出：

- `.npz`：完整 logits、logvar、`[N,M,K]` 随机概率及三种不确定性；
- `.csv`：逐窗口标签、预测、五类概率、不确定性和门控权重；
- `.json`：采样次数、模型配置和文件索引。

## 8. 一期结果保留与替换

保留：数据读取、按文件划分、质量检查、训练框架、温度校准、ECE/NLL/Brier、
风险-覆盖率、平台和记录级汇总。

替换：一期 M1-M5 是输出端后处理编号，不再作为新论文的模型消融编号。旧的 GRU
精修器默认关闭；它在跨工况实验中会降低性能，不能与新 M5 混称“不确定性门控”。

阈值新增 `hybrid` 模式：在可用覆盖率下检查风险上界；若目标无法满足，保留最低覆盖率
并写出 `risk_violation=true`，而不是通过几乎全拒制造一个看似很低的接受集风险。

## 9. 必须报告的结果

- Accuracy、Macro-F1、每类召回率和混淆矩阵；
- NLL、Brier、ECE及可靠性图；
- AUROC(error)、AUPRC(error)、AURC和Risk-Coverage；
- `U_A/U_E/U_total` 在正确、错误、域内、跨工况样本上的分布；
- 门控权重分布，以及 M4 对 M5 的直接比较；
- 参数量、单次推理耗时及 M/S 对性能和成本的影响。

不能只凭准确率判断不确定性模块是否有效，也不能把校准后的置信度称为绝对正确概率。

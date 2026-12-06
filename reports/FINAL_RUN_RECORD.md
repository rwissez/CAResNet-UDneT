# CAResNet-UD 五分类真实数据最终运行记录

记录时间：2026-12-02 22:25 — 2026-12-03（Asia/Shanghai）
项目：`C:\Users\nitro\Documents\Codex\2026-10-13\zo\windgear_ud`

> 本记录只写实际执行过的命令和实际产出的数字。未完成的实验在“限制与未完成”中明确列出。

## 1. 环境

| 项目 | 实际值 |
|---|---|
| Python | 3.11.9（`C:\Users\nitro\AppData\Local\Programs\Python\Python311`） |
| 工作 PyTorch | **2.15.0+cpu**（仓库内 `.pylibs`，CPU 训练） |
| CUDA 构建尝试 | 2.11.0+cu128（`.pylibs_cuda`，下载 2.6 GB） |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU，8 GB（注册表识别） |
| GPU 驱动 | 32.0.15.8205；`nvlddmkm` 服务 **Stopped** |
| CUDA 状态 | `nvidia-smi` 返回 exit 4（insufficient permissions）；`cuInit(0)` 返回 **100 CUDA_ERROR_NO_DEVICE**；`torch.cuda.is_available()=False` |
| CPU | 32 个逻辑处理器；PyTorch 默认 32 线程 |
| 依赖 | numpy 2.4.6 / scipy 1.17.1 / pandas 3.1.2 / scikit-learn 1.9.1 / matplotlib 3.11.2 / pytest 9.2.0 |

**结论：本机驱动服务未运行，无法使用 CUDA；正式训练全部在 CPU 上完成。**
这不是模型或代码问题。若需启用 GPU，需要管理员执行 `Start-Service nvlddmkm`（或重启后确认
服务处于 Running），然后设置：

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.pylibs_cuda;$PWD\.pylibs"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. 环境与测试命令

```powershell
# 依赖已在仓库 .pylibs 中；显式加入 PYTHONPATH（pip 全局环境无 torch）
$env:PYTHONPATH = "$PWD;$PWD\.pylibs"
python -m pytest -q
```

实际结果：**45 passed**（原有 34 项 + 新增数据划分/元数据/回归测试 + M1–M5 分解闭合测试；无失败）。
测试日志：`outputs/pytest_final_45.log`（早期 40 项通过日志在 `outputs/pytest_40.log`）。

## 3. 真实数据

### 3.1 下载

工作区、用户目录与全盘搜索最初均未找到 WT-Planetary 数据。经确认后按“少下载”口径准备：

- 原始目录：`data/wt_planetary/`
- 文件数：**25 / 40**
- 体积：**10.97 GiB**（11,781,812,336 bytes）
- 覆盖：
  - 工况 1：5 类 × 20/25/30/35 = 20 文件（完整）
  - 工况 2：5 类 × 20 r/s = 5 文件
  - 未下载：工况 2 的 25/30/35，共 15 文件
- 每个文件均通过 Git-LFS pointer 的 size + sha256 校验。
- 下载器：`scripts/fetch_wt_robust.py`（8 MB 分块、独立 chunk 文件、断点续跑、sha256 校验）。
  早期 `download_wt_parallel.py` 在末尾 chunk 会长时间停滞，已改用稳健下载器完成。
- 清单：`outputs/data_inventory.csv`；数据位置/删除说明：`DATA_LOCATION.md`。

### 3.2 文件级划分（防泄漏）

`scripts/make_ud_split.py` 生成 `data/wt_5class/`（硬链接，不额外占约 11 GB）：

| split | 工况 | 转速 | 每类文件 | 总文件 | 窗口 |
|---|---|---|---|---|---|
| train | 1 | 20/25 | 2 | 10 | 3000 |
| calib | 1 | 30 | 1 | 5 | 1500 |
| test | 1 | 35 | 1 | 5 | 1500 |
| test_ood | 2 | 20 | 1 | 5 | 1500 |

- `test` 是**同工况、未见转速**（不是随机同分布测试）；
- `test_ood` 是**未见工况**；
- 每个原始记录只进入一个 split；`split_manifest.csv` 记录 source/size/sha256/inode；
- 隔离审计 `outputs/data_split_audit.json`：`no_file_crosses_splits=true`，文件组交集为空；
- 标准化为逐窗 z-score（`per_window_std`），不使用测试集统计量。

### 3.3 质量检查

```powershell
python scripts/check_data.py --root data/wt_5class --layout presplit --channels 0 `
  --out outputs/quality/wt_5class
```

实际结果：**25 个文件，25 个 usable，0 个 flagged**。

- 使用 ch0 振动通道；
- 无 NaN、无 Inf、无空文件、无异常短文件；
- 文件长度 14,450,688 – 16,039,936 点，约 301–334 s @ 48 kHz；
- ch0 峭度 1.47–66.68，属于故障冲击的正常范围，未按“高峰值”粗暴删除；
- 类别与文件名/目录一致；详细逐文件指标见 `outputs/quality/wt_5class/quality_report.csv`。

## 4. 冒烟训练（真实数据，2 epoch）

```powershell
python scripts/run_experiment.py --config configs/wt_5class_ud.json `
  --models caresnet caresnet_ud_m0_gap caresnet_ud_m1 caresnet_ud_m2 `
           caresnet_ud_m3 caresnet_ud_m4 caresnet_ud_m5 `
  --seeds 0 --exp wt_5class_ud_smoke `
  --set data.layout=presplit train.epochs=2 train.early_stop_patience=2 --skip-quality
```

- 7 个模型均完成 2 epoch，loss 从 ~1.4 降到 ~0.9–1.2，训练/验证均有限；
- 保存、加载、校准、评估、逐样本导出全部跑通；
- M5 数值契约（`outputs/wt_5class_ud_smoke/contract_m5.json`）：
  - logvar ∈ [-3.281, -3.059]，有限；
  - U_A ∈ [1.028, 1.570]，U_E ∈ [0.0074, 0.0299]，U_total ∈ [1.293, 1.585]；
  - `U_A + U_E - U_total` 最大绝对误差 **0.0**；
  - gate ∈ [0.804, 0.985]（`H(p)/ln 5` 的理论范围 [0,1]）；
  - 梯度范数 44.06，132 个梯度张量全部有限；
  - M5 导出 `.npz` 全部数组 `isfinite=True`。
- 冒烟数字仅用于验证链路，不作为结论（2 epoch、M4 的 FEM 尚未收敛）。

## 5. 正式消融训练

```powershell
python scripts/run_experiment.py --config configs/wt_5class_ud.json `
  --models caresnet caresnet_ud_m0_gap caresnet_ud_m1 caresnet_ud_m2 `
           caresnet_ud_m3 caresnet_ud_m4 caresnet_ud_m5 `
  --seeds 0 1 2 --exp wt_5class_ud `
  --set data.layout=presplit --skip-quality
```

- 7 个模型 × 3 个种子 = **21/21 次运行全部完成**，每个目录都有 `best.pt`、`history.csv`、
  `train_info.json`、`metrics.json`、`predictions.csv`、`predictions_ood.csv` 和训练/评估图。
- 训练在 00:41 因会话中断被终止（当时已完成 M0–M2 共 12 次）；09:55 用同一命令续跑，
  代码按“metrics.json + best.pt 已存在即复用”跳过 12 次已完成运行，只补 M3–M5，
  10:30 完成。没有覆盖已完成训练。
- 实际使用 CPU（32 线程）；`--set data.layout=presplit` 把 flat 配置切到文件级 presplit 树，
  其余模型/训练/校准设置与 `configs/wt_5class_ud.json` 完全一致。
- 训练日志：`outputs/wt_5class_ud_train.log`；汇总：`summary.csv` / `summary_mean_std.csv` / `summary.md`。

### 5.1 三种子均值（test：工况 1，35 r/s 留出）

| 模型 | Accuracy | Macro-F1 | ECE↓ | NLL↓ | AURC↓ | AUROC(err)↑ |
|---|---|---|---|---|---|---|
| M0 CAResNet | **0.6593±0.0425** | **0.6052±0.0433** | 0.1114±0.0315 | **1.1696±0.0963** | **0.2142±0.0291** | 0.6470±0.0176 |
| M0-gap | 0.5973±0.0612 | 0.5293±0.0859 | **0.1005±0.0355** | 1.2196±0.1430 | 0.2619±0.0482 | **0.6895±0.0676** |
| M1 | 0.6031±0.0431 | 0.5266±0.0710 | 0.1129±0.0155 | 1.2344±0.0764 | 0.2687±0.0544 | 0.6599±0.1143 |
| M2 | 0.6093±0.0408 | 0.5391±0.0694 | 0.1447±0.0604 | 1.2128±0.1173 | 0.2667±0.0460 | 0.6643±0.0702 |
| M3 | 0.5933±0.0554 | 0.5180±0.0835 | 0.1161±0.0233 | 1.2522±0.0610 | 0.3296±0.1080 | 0.6056±0.1581 |
| M4 | 0.6116±0.0499 | 0.5677±0.0499 | 0.1686±0.0528 | 1.2491±0.0724 | 0.2740±0.0398 | 0.6048±0.1126 |
| M5 | 0.6116±0.0732 | 0.5517±0.0803 | 0.1411±0.0642 | 1.2187±0.1337 | 0.2626±0.0106 | 0.6474±0.0793 |

### 5.2 跨工况 OOD（工况 2，20 r/s）

| 模型 | Accuracy | Macro-F1 | ECE↓ | AURC↓ |
|---|---|---|---|---|
| M0 | 0.5291±0.0337 | 0.4831±0.0309 | 0.1415±0.0293 | 0.2986±0.0593 |
| M0-gap | 0.4664±0.0415 | 0.3991±0.0492 | 0.2201±0.0777 | 0.3126±0.0739 |
| M1 | 0.4956±0.0680 | 0.4549±0.0679 | 0.1967±0.0817 | 0.3150±0.0600 |
| M2 | 0.4958±0.0106 | 0.4447±0.0231 | 0.1919±0.0373 | 0.2936±0.0223 |
| M3 | 0.4838±0.0685 | 0.4402±0.0653 | 0.2013±0.0336 | 0.3164±0.0567 |
| **M4** | **0.5793±0.0266** | **0.5267±0.0217** | **0.1214±0.0512** | **0.2378±0.0472** |
| M5 | 0.4869±0.0827 | 0.4324±0.0857 | 0.2315±0.0670 | 0.3315±0.0505 |

> 结论：**M5 没有优于 M4**；M0 仍是域内最好，M4 是跨工况最好。完整判读见
> [`reports/UD_ABLATION_REPORT.md`](UD_ABLATION_REPORT.md)。

## 6. M5 详细导出

```powershell
# 对每个 seed × {test, test_ood} 执行；下面以 seed0 test 为例
python scripts/export_ud_predictions.py `
  --checkpoint outputs/wt_5class_ud/caresnet_ud_m5/seed0/best.pt `
  --split test --mc-samples 20 --aleatoric-samples 8 `
  --out outputs/wt_5class_ud/m5_seed0_test
```

实际完成 6 份导出（seed 0/1/2 × test/test_ood）：

| 输出 | n | npz 大小 | 内容 |
|---|---|---|---|
| `m5_seed0_test` | 1500 | 1.22 MB | logits_final/logits_mean/logvar/logits_mc/probabilities_mc/probabilities_mean/U_A/U_E/U_total/gate |
| `m5_seed0_test_ood` | 1500 | 1.23 MB | 同上 |
| `m5_seed1_test` / `_ood` | 1500 | ~1.22 MB | 同上 |
| `m5_seed2_test` / `_ood` | 1500 | ~1.23 MB | 同上 |

每个导出还带逐窗口 `.csv`（标签、预测、五类概率、U_A/U_E/U_total、gate、logvar）和 `.json`
（采样次数、模型配置、checkpoint 路径）。

### 6.1 M5 seed0 数值契约（`outputs/contract_final.log` / `contract_m5_seed0.json`）

- `logvar ∈ [-4.453, -3.493]`，均值 -3.890，有限；
- `U_A ∈ [0.0880, 1.1441]`，均值 0.2634；`U_E ∈ [0.00068, 0.02968]`，均值 0.00550；
- `U_total ∈ [0.0892, 1.1737]`，均值 0.2689；
- `U_A + U_E − U_total` 最大绝对误差 **0.0**；
- `gate ∈ [0.0554, 0.7293]`，均值 0.1671（`H(p)/ln 5` 的 [0,1] 范围内）；
- 单 batch 反向传播梯度范数 169.3，132 个梯度张量全部有限。

6 份导出的 `U_A+U_E=U_total` 最大误差均为 **0.0**（`analysis/m5_uncertainty_closure.csv`）。

## 7. 汇总与检查

```powershell
python scripts/analyze_ud_results.py `
  --exp outputs/wt_5class_ud --exports outputs/wt_5class_ud `
  --out outputs/wt_5class_ud/analysis --seeds 0 1 2 --uncertainty-models

python scripts/benchmark_inference.py `
  --exp outputs/wt_5class_ud --seed 0 --device cpu `
  --out outputs/wt_5class_ud/benchmark.json
```

分析产物：`outputs/wt_5class_ud/analysis/`
（`report.md`、`runs.csv`、`summary_mean_std.csv`、`per_class_mean.csv`、`uncertainty_by_model.csv`、
`m5_uncertainty_by_group.csv`、`m5_uncertainty_closure.csv`，以及
`fig_ablation.png`、`fig_m4_vs_m5.png`、`fig_risk_coverage.png`、`fig_m5_uncertainty_test.png`、
`fig_m5_uncertainty_test_ood.png`、`fig_m5_confusion.png`）。

关键检查结果：

1. **M1/M2/M3 确实区分两类不确定性**：M1 `U_A=0.2833, U_E=0`；M2 `U_A=0, U_E=0.2591`；
   M3 `U_A=0.1717, U_E=0.0039`（U_A 占 97.8%，U_E 仅 2.2%）。三者的
   `U_A+U_E-U_total` 均为 **0.0**。
2. **M3/M5 的认知不确定性很弱**：U_E 只占总量约 1.8%–2.2%，说明随机通道 mask 产生的模型分歧
   远小于偶然不确定性。
3. **M5 vs M4**：test Accuracy 均值相同（0.6116），M5 的 AURC（0.2626 vs 0.2740）和 ECE
   （0.1411 vs 0.1686）略好、macro-F1 略差；但 OOD Accuracy **M4 0.5793 vs M5 0.4869**。
   因此 M5 不是稳定优于 M4，见 `UD_ABLATION_REPORT.md` 第 6 节。
4. **risk_violation**：18/21 次运行为 `true`。calib 接受集风险通常 13.8%–25.1%，高于目标
   10%；hybrid 保留 52.0%–80.0% 的实际覆盖并显式标记，没有用“几乎全拒”掩盖。
   三个例外是 M0/M2/M4 的 seed2，它们以 52.0%/54.3%/61.0% 覆盖满足 8.3%–8.4% 风险。
5. **wear 问题**：`wear→missing_tooth` 在全部 21 次运行中都是 **0/300**；真正的坍缩是
   `missing_tooth→wear`（M5 89.3%）和 `broken→wear`（M5 62.0%）。M5 的 missing_tooth
   recall 仅 1.1%，wear recall 99.4%。
6. **成本**（seed0，test 1500 窗口，CPU）：M0 0.331 ms/窗口；M4 0.641 ms/窗口；
   M5 0.944 ms/窗口（M0 的 2.85 倍）。M5/M4 参数量 1,473,524，M0 171,183。

> 分析脚本在训练后修复了一个真实 bug：M2 的 `U_E` 曾不是 `U_total`，导致
> `U_A+U_E≠U_total`。修复不影响 M2 的 logits/损失/准确率，因此未重训；已补
> M1–M5 闭合测试，全套 45 项测试通过。

## 8. 限制与未完成

1. **数据只下载了 25/40 个文件**：工况 2 的 25/30/35 r/s（15 个文件）未下载，因此
   本报告不是完整 40 文件 speed-holdout 的结果。补数据命令见 `DATA_LOCATION.md`。
2. **GPU 不可用**：`nvlddmkm` 服务 Stopped，`nvidia-smi` 权限不足，`cuInit(0)=100`；
   CUDA 版 PyTorch 2.11.0+cu128 已安装但无设备。全部训练/推理为 CPU 32 线程，
   推理时间不能外推到 GPU。
3. **数据预算小**：训练集每类只有 2 个文件（1500 个训练窗口）；test/test_ood 各 1500 窗口。
   seed 间差异常与模型间差异同量级，不能做显著性结论。
4. **test 不是随机同分布测试**：test 是工况 1 的 35 r/s 留出（训练只有 20/25 r/s）；
   calib 是 30 r/s。温度与阈值在 30 r/s 上拟合、在 35 r/s 上评估，存在转速迁移。
5. **OOD 只有一个转速**（工况 2 的 20 r/s），不能覆盖 25/30/35 r/s 的跨工况行为。
6. **M2 训练耗时异常**（344–357 s/次，M1/M3 约 140–150 s）：发生在 CPU 调度异常时段，
   同一时段多个模型都出现 10–20 s 的慢 epoch；保留为实际观测，不作为模型成本结论。
7. **训练在 00:41 中断过一次**：会话中断导致进程被杀，当时已完成 12/21；09:55 续跑成功，
   没有覆盖已完成运行。这是运行环境事件，不是训练失败。
8. **未做**：完整 40 文件 speed-holdout、工况 2 多转速 OOD、M0–M5 的 epoch/窗口数敏感性、
   BCTS/ECE 校准对比、跨工况领域自适应、记录级阈值校准。`scripts/train_refiner.py` 的
   一期 GRU 精修器没有混入本次 M5。
9. 一期结果（`reports/` 旧报告、`outputs/` 旧实验）没有被删除或覆盖；本次只新增
   `outputs/wt_5class_ud*`、`data/wt_5class`、`outputs/quality/wt_5class` 等。

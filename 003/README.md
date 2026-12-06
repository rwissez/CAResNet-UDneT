# Experiment 003：分阶段不确定性重建训练

本实验不修改门控公式，验证联合训练是否让模型绕过了 UDL 与诊断门控。

## 正式训练

在父项目根目录运行：

```powershell
python 003/train_staged.py --config 003/config.json --device cuda
```

## 快速链路检查

```powershell
python 003/train_staged.py --config 003/config.json --device cuda --smoke
```

终端会逐 batch 显示当前 Stage、loss、classification loss、reconstruction NLL 和 accuracy；每个 epoch 打印验证 accuracy、macro-F1 以及门控均值/标准差。

实时训练图：

```text
003/outputs/seed0/fig_training_live.png
```

正式结果：

```text
003/outputs/seed0/metrics.json
003/outputs/seed0/stage_a_metrics.json
003/outputs/seed0/comparison.md
003/outputs/seed0/history.csv
003/outputs/seed0/parameter_deltas_stage_*.json
```

`metrics.json` 只包含独立 test/OOD 正式评估；calib 仅用于早停和温度校准。

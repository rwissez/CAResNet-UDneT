# UDNet-CAResNet 本地训练

本配置只运行最终主模型，不运行 M0-M5 消融。模型使用全部 10 个 train 文件；现有 calib
用于早停与训练后的温度校准，test 和 test_ood 不参与训练、早停或阈值拟合。

## 1. 环境与数据审计

在 PowerShell 中进入项目：

```powershell
Set-Location "C:\Users\34748\Desktop\ai4engine\windgear_ud\windgear_ud"
python -c "import torch; print(torch.__version__); print('CUDA=', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
python scripts/audit_udnet_data.py --config configs/wt_5class_udnet_caresnet.json --skip-forward
python -m pytest -q
```

审计应报告 25 个文件：train 10、calib 5、test 5、test_ood 5。若 CUDA 为 False，先修复
PyTorch/CUDA 环境；四层 UDL 在 CPU 上完整训练会非常慢。

## 2. GPU 冒烟运行

```powershell
python scripts/run_experiment.py `
  --config configs/wt_5class_udnet_caresnet.json `
  --models udnet_caresnet --seeds 0 --exp wt_udnet_smoke --device cuda `
  --set train.epochs=1 data.max_windows_per_file=8 model.ud.train_mc_samples=2 model.ud.val_mc_samples=2 model.ud.eval_mc_samples=2 eval.batch_size=2 `
  --skip-quality --force-retrain
```

冒烟运行通过后删除或保留 `outputs/wt_udnet_smoke` 均可；正式实验使用不同实验名，不会覆盖它。

## 3. 正式训练

```powershell
python scripts/run_experiment.py `
  --config configs/wt_5class_udnet_caresnet.json `
  --models udnet_caresnet --seeds 0 --exp wt_5class_udnet_final --device cuda `
  --skip-quality
```

训练过程中终端进度条实时显示：

```text
epoch / batch / ETA / loss / cls / nll / time / spec / acc / lr
```

每个 epoch 结束后立即更新：

```text
outputs/<实验名>/udnet_caresnet/seed0/history.csv
outputs/<实验名>/udnet_caresnet/seed0/fig_training_live.png
```

`fig_training_live.png` 包含总损失及分类/重建损失分解、训练与验证准确率、验证
macro-F1 和学习率。训练未结束时也可以直接打开该图片查看当前趋势。

中断后重新执行同一命令：已有完整 `best.pt + metrics.json` 会跳过；只有权重而评估未完成时会复用
权重继续校准和评估。只有明确需要覆盖训练时才加 `--force-retrain`。

显存不足时首先覆盖 batch size，不修改网络：

```powershell
--set train.batch_size=2 eval.batch_size=4
```

## 4. 结果位置

正式结果位于：

```text
outputs/wt_5class_udnet_final/udnet_caresnet/seed0/
```

主要文件：`best.pt`、`history.csv`、`metrics.json`、`predictions.csv`、
`predictions_ood.csv`、`fig_training_live.png`。逐窗口预测表除分类概率和熵外，还包含：

- `reconstruction_aleatoric`
- `reconstruction_epistemic`
- `reconstruction_total`
- `diagnosis_raw_weight`

这些字段给出每个分类窗口的重建不确定性和原始信号回退比例。

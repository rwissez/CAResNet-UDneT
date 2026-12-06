# 005：类别条件的特征域对齐

## 研究问题

004 表明直接特征修正比波形重建更适合当前监督条件，但 `root_crack`、`broken`、`wear` 在跨工况时仍发生系统性混淆。005 检验这些错误是否来自工况导致的特征分布偏移。

## 模型修改

以公平 Stage A CAResNet 为骨干，保留原始分类直通路径；在分类特征图后加入轻量残差适配器和不确定性门控。训练使用分类交叉熵为主，加入类别条件 CORAL 对齐项，使训练集 20/25 转速的同类特征统计靠近。calib 30 转速只用于早停、温度和阈值拟合，test/test_ood 完全留出。

门控必须输出逐通道、逐时间位置的值，并报告正确/错误样本、各类别和各工况的分布。门控是否有效由错误识别 AUROC 和 Test/OOD 的逐类风险覆盖率验证，而不是由 gate 均值判断。

## 控制变量与成功标准

- 与 Stage A 使用同一数据划分、种子和 CAResNet 初始化。
- 保留原始分类损失，适配器使用较小容量和较小学习率。
- 只在校准集早停；最终只报告独立 Test/OOD。
- 主要成功标准：Test Macro-F1 不低于 Stage A 的 72.01% 太多，同时 OOD Macro-F1 超过 Stage A 的 37.24%；若只提升 OOD 但 Test 明显下降，则判定为过度域对齐。

## 不做的事情

不预测干净波形，不注入人工噪声作为重建目标，不使用高斯或拉普拉斯重建 NLL，不把测试集用于对齐或调参。

## 运行

在项目根目录的 PowerShell 中执行：

```powershell
python 005/train.py --device cuda --smoke
python 005/train.py --device cuda
```

正式输出在 `005/outputs/seed0/`：每轮更新 `history.csv`、`fig_training_live.png` 和最佳 `best.pt`；结束后写 `metrics.json`、`predictions.csv`、`predictions_ood.csv` 与混淆矩阵。`--smoke` 使用少量窗口写入 `005/outputs/smoke/`，仅检查链路，不用于结论。

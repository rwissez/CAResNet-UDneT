# 004：不确定性门控的特征修正分类

原始振动窗口直接送入 CAResNet；在最后的时序特征图上学习残差修正和逐通道、逐位置门控，再分类。不修改输入波形，不使用重建 NLL。随机通道屏蔽产生的修正分歧是特征层代理量，**不等于经过校准的故障概率或真实噪声方差**；可信决策仍使用校准后的类别概率和熵。

默认从 `003/outputs/seed0/stage_a_best.pt` 初始化公平 CAResNet 基线。若该文件不存在，先完成 `003` 的 Stage A。训练集仍为工况 1 的 20/25 转速，calib 为工况 1 的 30 转速；只用 calib 早停、温度校准和阈值拟合。Test 为工况 1 的 35 转速，OOD 为工况 2 的 20 转速，均只在训练结束后评估。

```powershell
Set-Location 'C:\Users\34748\Desktop\ai4engine\windgear_ud\windgear_ud'
python 004/train.py --device cuda --smoke
python 004/train.py --device cuda
```

每批终端打印总 loss、分类 loss、一致性 loss。每轮更新 `004/outputs/seed0/history.csv`、`fig_training_live.png`、`best.pt`。结束后输出 `metrics.json`、Test/OOD 逐窗口预测和评价图。`--smoke` 写到 `004/outputs/smoke`，不代表正式结果。

模型初始为恒等残差，分类输出与 Stage A 基线相同。模型性能是否优于 Stage A、003 或高斯/拉普拉斯联合训练，只能由正式 Test/OOD 结果判断；不要用测试集选择训练轮次或调整超参数。

# 010：门控前的收益可预测性验证

先运行 009，再执行 `python 010/analyze_gain.py`。此步骤比较“原模型错误风险”和“采用 009 修正后错→对”的关系，输出每窗口收益/损害及各划分的收益风险 AUROC。Test/OOD 仅作最终诊断，不训练或选择门控。

完整训练命令：`python 010/train.py --device cuda`。它重用 007 已保存的两折独立 CAResNet，分别在每折训练文件上训练新的修正分支，对未参与训练的文件生成 OOF 错→对标签。收益头和标量门控只从 OOF 学习；calib 选门控轮次；最后才评估 Test/OOD。输出 `fold_*/manifest.json`、`oof_counts.json`、`history.csv`、`selection.json`、`comparison.csv` 与逐窗口 CSV。

若 OOF 完全没有错→对，程序写入 `blocked.json` 并停止训练收益门控。这是数据条件不满足，不是训练成功。主模型训练集预测不能冒充 OOF，Test/OOD 的收益标签不能用于梯度更新。

正式运行 `outputs/formal/`：3000 个 OOF 窗口仅 3 个修正有益、1 个修正有害；最佳门控轮次 0，跨窗口门控标准差 0。Test 75.87%、OOD 55.60%，均低于 009。此结果说明目前不能声称收益门控有效；样本极少，收益头训练虽能运行，却无法支持稳定泛化结论。需先改善留出速度上的 009 修正，积累真实正向收益样本。

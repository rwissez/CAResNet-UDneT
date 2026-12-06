# 015/B：物理失配接入门控

`python 015/b/train.py` 在 014 相同的 007 折外窗口上训练门控，额外输入 015/A 的无标签物理参考距离，并让物理缺齿修正量随距离增大而衰减。保留 014 作直接对照，calib 只选轮次，test/OOD 只评估。输出最佳权重、逐轮损失和逐窗口预测。

该距离来自同一种 WT 几何下的七项物理特征，不能代表已验证的跨工件不确定性。当前训练也没有足够磨损失效例子；B 是否改进，以完整错→对/对→错和 OOD 磨损召回为准。

旧 25 文件协议的首轮 B 对照保存在 `outputs_legacy25`：test 76.67%，test_ood 56.13%，OOD 磨损 0%；低于 014 的 78.80% 和 56.80%，因此不能声称加入参考距离有收益。

新 40 文件协议先用 `python 007/train.py --config 015/b/config_40.json --fresh-baseline --device cuda --output 015/b/outputs_40/pipeline` 从头训练 007 A/B 和速度留出折；再用 `python 015/b/train.py --source 015/b/outputs_40/pipeline --audit 015/a/outputs_40/audit --output 015/b/outputs_40/gate` 训练 B。40 文件结果必须与同一新协议下的 A/B 和无距离门控比较，不能直接与旧 25 文件百分比比较。

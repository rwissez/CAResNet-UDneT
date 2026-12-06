# 007：一次执行、三个阶段、同窗口可追溯对照

执行：`python 007/train.py --device cuda`。快速流程检查：`python 007/train.py --device cuda --smoke`。
已有输出不会覆盖，重跑请使用 `--output 007/outputs/run_02`。
如需在同一次命令中从头训练 A，再训练 B/C，使用 `python 007/train.py --device cuda --fresh-baseline --output 007/outputs/fresh_01`。
默认复用的检查点必须已在本地存在；仓库不会上传大体积模型权重。

## 训练线

| 阶段 | 输出 | 可训练部分 |
|---|---|---|
| A 原 CAResNet | `fc(F)` | 默认复用 006 已选定的 4096 基线，无新训练 |
| B 特征修正 | `fc(F+Δ)` | 多尺度卷积修正分支，基线冻结 |
| C 错误风险与局部门控 | `fc(F+g(F,Δ,u)·Δ)` | 风险头和时序/通道门控，基线及修正分支冻结 |

修正分支读取原特征和包络 1–8 阶、峭度、峰值因子；不重建或去噪输入。
包络阶次使用数据里的名义转速（Hz），并非真实键相同步阶次跟踪。
新增输入本身也可能贡献提升，因此 A→B 不能单独归因于门控；B→C 才是当前训练线中门控的增量。

风险头预测“原分类器在此窗口出错的概率”，不声称分解偶然/认知不确定性。
标签是训练文件留出预测的真实正误，不人为标低置信度、不改真实类别。
两个训练速度互相留出；每折从随机初始化训练独立 CAResNet 和修正分支。
风险头和门控只使用这些留出预测训练。各折分类头用于各自特征，避免混用分类权重。
跨折的特征坐标并不保证对齐，共享门控的迁移效果需要结果验证。
修正/门控保留第 0 轮候选；若训练损害验证表现，可以选中初始候选，结果会明确记录。

## 数据与选择

沿用 train / calib / test / test_ood 的原文件分离，窗口 4096、步长 2048、通道 0。
描述符归一化只拟合当前训练部分。calib 用于早停与温度校准，不参与梯度训练。
最终所有阶段权重固定后，再评估 test / test_ood。温度缩放不改变分类 argmax。
项目历史已经查看过这些测试集，因此本轮属于开发对照；不能当作全新独立的确认性测试。
单种子三阶段结果不等于统计显著的消融结论；当前优先跑通完整方法。

## 保存的数据流

默认目录 `007/outputs/pipeline_007/`：

- `stage_a.pt`、`B/best.pt`、`C/best.pt`、`final_model.pt`：各阶段权重及最终可加载模型。
- `A|B|C/train|calib|test|test_ood.csv`：相同 sample_id 和窗口 SHA256、真实类别、预测类别、logits、概率、置信度、熵、门控均值/标准差、修正比例、原模型错误风险。
- 同名 `.npz`：窗口 ID、标签、logits、概率、池化特征、输入描述符。保存的是可分析的特征摘要，非全部原始时序特征图。
- `oof/fold_*/held_stream.pt`：留出窗口的完整特征、修正量、决策特征、logits 和文件元数据。
- `comparison.csv/png`：三阶段分类与可信度指标对照。
- `transitions.csv`：逐类、逐阶段的错→对、对→错、对→对、错→错计数。
- `*/test_metrics.json`、`*/test_ood_metrics.json`：混淆矩阵、每类召回率及文件级预测。
- `B|C/history.csv`、`training.png`：每轮 loss 与验证 macro-F1，终端同步打印。
- `completed.json`：仅在最终导出成功后生成；`smoke=true` 的结果不得用于报告。

完整时序特征流默认保存到 `feature_streams/<split>/`，按 64 个窗口分块，以 float32 无损保存 A 特征、B 的修正量、C 的门控图。根据 manifest 中公式可还原全部三个特征图，避免重复保存相同部分。
`trajectories_*.csv` 把同一窗口的三阶段预测并列；`confusion_comparison.png` 展示六张最终混淆矩阵。
`risk_diagnostics.json` 检查风险对原分类器错误的 AUROC/Brier，以及门控和修正量是否退化成常量/零。
重建报告可执行 `python 007/report.py 007/outputs/pipeline_007`；重新导出完整特征可执行 `python 007/export_features.py 007/outputs/pipeline_007 --device cuda`。这两项均不重新训练。

`inference.DiagnosticPipeline` 可直接加载最终模型；输入标准化窗口与已知名义转速，不需要真实类别。
输出 A/B/C 原始 logits、门控图、特征修正量和风险。部署概率需另加载各阶段 `calibration.json` 的温度。

最终评估固定 float32、关闭 TF32 和 cuDNN 自动调优，并保存实际使用的特征到 `feature_cache/`。完整流导出直接复用这些特征。
只重跑固定模型评估：`python 007/pipeline_evaluate.py 007/outputs/pipeline_007 --device cuda`。
核对原权重未变、留出文件分离和推理一致性：`python 007/verify_run.py 007/outputs/pipeline_007 --device cuda`。

# 拉普拉斯后台训练与正式基线流水线设计

## 目的

在 Windows 本地用户会话中启动与 Codex/终端生命周期解耦的训练任务。任务必须完成拉普拉斯训练、独立 test/OOD 评估和 Gaussian/Laplace/历史 CAResNet 基线生成，不能用验证集结果代替最终结果。

## 成功条件

任务只有同时满足以下条件才写入 `status.json: completed`：

1. `outputs/wt_5class_udnet_laplace/udnet_caresnet/seed0/best.pt` 存在；
2. 同目录 `metrics.json` 同时包含 `test.V2` 与 `ood.V2`；
3. `outputs/wt_5class_likelihood_baseline/likelihood_baseline.csv` 和 `.md` 存在；
4. 生成 `model_revision_recommendation.md`，以 test/OOD 指标而非验证峰值给出修正建议。

任何命令失败、CUDA 超时或产物不完整都写入 `failed`，保留退出码和日志，不生成虚假的完成标记。

## 选择的方案

采用本地 PowerShell 后台流水线：

- `start_laplace_pipeline.ps1`：避免重复启动，创建独立隐藏进程并记录 PID；
- `run_laplace_pipeline.ps1`：等待 CUDA，顺序执行正式训练、产物校验、基线生成和建议报告；
- `status_laplace_pipeline.ps1`：打印 PID、状态、当前 epoch、最佳验证指标、日志尾部和最终 test/OOD；
- `stop_laplace_pipeline.ps1`：只终止状态文件中记录的训练进程及其子进程，不按名称批量杀进程。

后台进程的 stdout/stderr、PID 和 JSON 状态统一放在：

`outputs/wt_5class_udnet_laplace/background/`

## 训练与恢复策略

- 使用现有拉普拉斯配置、seed=0、80 轮上限和 patience=12；Gaussian 对照保持现有正式结果不重训。
- 默认不加 `--force-retrain`：若完整 `metrics.json` 已存在则复用；若只有训练中间产物，训练器依据现有契约处理。
- 每次验证指标刷新时立即原子保存 `best.pt`，防止长任务中断后最优权重丢失。
- 启动前循环检测 `torch.cuda.is_available()`；超时则失败，不回退 CPU，以免产生不可接受的训练时长和不一致实验环境。

## 正式对比与模型修正报告

对照三行：历史 CAResNet、Gaussian UDNet、Laplace UDNet。历史 CAResNet 标注为非完全受控基线，因为旧数据划分只使用了 5 个训练文件；Gaussian 与 Laplace 才是仅似然不同的受控比较。

修正建议按以下优先级生成：

1. OOD macro-F1 / accuracy：跨工况诊断能力；
2. test macro-F1 / accuracy：同分布分类能力；
3. ECE、NLL、AURC、选择性风险：置信度可追溯与拒识质量；
4. 若 Laplace 分类更好但校准更差，优先保留 Laplace 重建并重新校准；
5. 若 Laplace OOD 更差，优先降低重建 NLL 权重或限制不确定性门控强度，而不是直接扩大模型；
6. 若两者分类接近，以 OOD AURC/ECE 更优者作为主模型，另一者作为消融对照。

## 非目标

- 本轮不做多 seed、消融实验或新架构搜索；
- 不使用验证集峰值填写 test/OOD；
- 不覆盖 Gaussian 正式模型和历史原始指标。

## 验证

- 先为产物校验、状态迁移和建议规则写失败测试；
- 脚本支持 `-DryRun`，验证命令顺序而不启动训练；
- 完成实现后运行完整 `pytest`；
- 真正启动后由状态脚本和文件校验确认任务是否完成。

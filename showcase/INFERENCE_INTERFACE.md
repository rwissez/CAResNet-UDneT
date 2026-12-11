# 推理接口 v1.0

适配器需提供 `model_id`、`model_version`、`available()`、`schema()`、`load()`、`validate(signal, sample_rate, channel)`。未来 HierSOIP 包应在验证后实现逐窗推理事件及记录聚合。事件至少包含 `run_id`、窗口索引、采样起点、五类概率、预测类别、实际可提供的不确定性字段。

统一输出字段：`schema_version`、`run_id`、`model_id`、`model_version`、`input_id`、`input_metadata`、`window_predictions`、`record_probabilities`、`predicted_class`、`predictive_uncertainty`、`parameter_uncertainty`、`branch_disagreement`、`record_risk`、`warnings`、`agent_action`、`decision_evidence`、`processing_time`、`limitations`、`state`。不支持的数值必须为 JSON `null`。

类别顺序固定：`healthy, broken, missing_tooth, root_crack, wear`。概率必须非负且每行和为 1。每条结果必须记录模型来源和版本；不可将 M5 输出标为 Phase 2.5。

当前：`M5Adapter` 可真实推理；`Phase25ReplayAdapter` 只读实验产物；`HierSOIPAdapter` 返回未就绪。研究 Agent 导出新包时需提供：封存权重、输入采样/通道/转速/齿轮参数 schema、预处理入口、逐窗概率与不确定性、记录聚合与决策策略、校准版本、最小真实文件测试及模型版本。验证通过后才将 `available()` 改为真。

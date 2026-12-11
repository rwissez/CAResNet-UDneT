# 实施审计

- `showcase/app.py` 原有七页以研究展示为主；M5 可对示例、MAT、NPY 进行真实推理，但同步调用且缺少任务、历史和告警。
- `windgear/service.py` 已提供 checkpoint 加载、逐窗预测、平滑、记录聚合及熵决策。其科学实现保持只读。
- M5 权重与校准元数据位于 `assets/model/`。M5 只使用单通道；此前 UI 默认取 MAT 第一个通道，现要求操作者选择。
- Phase 2.5 只有实验 CSV 和研究代码。E3 汇总没有逐记录最终 Agent 动作，不可作为在线推理接口。
- `showcase/run.py` 仍启动原 `app.py`。原前端备份位于 `archive/app_before_platform_redesign.py`；本轮调整保留在同一入口。
- 原结果页的图表及文档入口可复用；原导航和 M5 同步工作台需要重组。

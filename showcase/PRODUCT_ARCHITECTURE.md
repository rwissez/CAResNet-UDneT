# 产品架构

`app.py` 为唯一 Streamlit 入口；`operational_ui.py` 管理七个操作页面；`diagnosis_platform.py` 提供模型适配、后台任务和 JSON 存档。研究代码及检查点只读。

输入文件 → 格式/通道/有限值检查 → M5Adapter → 按 16 窗真实推理 → 已完成窗口事件 → 调用原 M5 平滑和聚合 → 决策证据/告警 → `runtime/runs/<run_id>.json`。

后台线程与 Streamlit 页面分离，页面每秒读取一次任务快照。任务按输入哈希去重；取消在批次边界生效。任务状态为 IDLE、VALIDATING、PROCESSING、INFERRING、ASSESSING_RISK、COMPLETED、FAILED、CANCELLED。处理耗时为实际墙钟时间。

历史回放读取 Phase 2.5 E3 原产物及本机对应 MAT 波形。该 CSV 只有记录级指标，回放位置上不展示虚构的逐窗预测。真实传感器接入尚未提供。

当前记录保存在本机文件，适合单机演示。多用户生产环境需要身份管理、访问隔离、持久队列与设备接入服务。

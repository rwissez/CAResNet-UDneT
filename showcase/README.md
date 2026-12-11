# WindGear 智能诊断工作站

基于 Streamlit 的研究型批量诊断界面。在线推理调用 `FINAL_RESEARCH_STAGE/windgear_backend_adapter.py`，模型权重和策略取自 `phase4_targeted_repair/model_bundle_v2/`。前端展示后端报告，不自行决定类别、校准概率或 Agent 动作。

## 安装和启动

从仓库根目录运行：

```powershell
py -3 -m pip install -r showcase/requirements.txt
py -3 showcase/run.py
```

启动脚本会检查依赖和模型包，并打印本地访问地址。首次推理需要加载 PyTorch；CPU 可运行但可能较慢。

## 使用流程

1. 在「在线诊断」上传 `.MAT` / `.npy`，或选择本机验证记录。
2. 输入真实转速；`.npy` 必须输入真实采样率。检查双通道映射和信号质量。
3. 启动上传触发的批量推理，查看五类概率及最终 `ACCEPT` / `HUMAN_REVIEW` 动作；`REASSESS` 是后端可执行的中间步骤。
4. 在「信号分析」查看原始波形、频谱、窗口概率与不确定性，并跳转到可疑窗口对应的信号片段。
5. 在「可信度与智能体」查看风险、分支差异、触发规则和重评估轨迹；在「诊断历史」比较记录并导出完整 JSON。

记录索引保存在本机 `showcase/runtime/windgear_history.db`。原始信号默认仅在当前会话临时保留；需要长期回看波形时选择本地保留策略。工作站不接入连续传感器流。

## 验证与边界

运行 `py -3 -m pytest showcase/tests -v`。已执行的真实推理、浏览器测试、性能数据及未覆盖项见 [前端验收报告](FRONTEND_COMPLETION_REPORT.md)。后端输入与输出字段见 [接口契约](../FINAL_RESEARCH_STAGE/FRONTEND_BACKEND_CONTRACT.md)。

40–55 Hz 是已检查的高转速修复评估工况；工作站会标记实验性结果。本模型依赖 WT-Planetary 的传感器、采样率与运动学设置，未证明跨设备泛化，也未获无人值守运行验证。

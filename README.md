# WindGear · 风电齿轮箱智能诊断

WindGear 将振动波形、物理特征和不确定性分析用于五类齿轮箱故障诊断。当前研究工作站使用冻结的 WindGear v2 后端，可处理真实 `.MAT` / `.npy` 文件，展示逐窗和记录级证据，并保存可追溯的 Agent 决策报告。

> **研究边界：** 40–55 Hz 数据已用于失效分析与修复评估，不能再称为未触碰的独立外部验证。系统尚未证明跨设备泛化，也不适合无人值守运行决策。

## 快速开始

在本仓库根目录运行：

```powershell
py -3 -m pip install -r showcase/requirements.txt
py -3 showcase/run.py
```

启动脚本会检查依赖和模型包，并打印本地访问地址。在线诊断必须填写真实转速；`.npy` 还必须填写真实采样率。选择两个振动通道后启动上传触发的批量推理。详细流程见 [工作站 README](showcase/README.md)。

## 研究与接口

| 内容 | 入口 |
| --- | --- |
| Phase 3 冻结基线与历史评估 | [总结](phase3_unified_diagnosis/00_EXECUTIVE_SUMMARY.md) |
| Phase 4 针对性修复和模型选择 | [总结](phase4_targeted_repair/00_EXECUTIVE_SUMMARY.md) |
| 最终研究状态与限制 | [完成状态](FINAL_RESEARCH_STAGE/RESEARCH_COMPLETION_STATUS.md) |
| 原始信号推理接口 | [后端契约](FINAL_RESEARCH_STAGE/FRONTEND_BACKEND_CONTRACT.md) |
| 不确定性和 Agent 规则 | [Agent 接口](FINAL_RESEARCH_STAGE/FINAL_AGENT_INTERFACE.md) |
| 前端实现与实测 | [验收报告](showcase/FRONTEND_COMPLETION_REPORT.md) |
| 早期实验路线 | [研究路线图](RESEARCH_ROADMAP.md) |

## 工作站能力

- 上传 `.MAT` / `.npy`，检查转速、采样率、通道和信号质量。
- 运行冻结的神经网络与物理特征联合推理，查看五类概率及逐窗热图。
- 查看原始波形、频谱、预测熵、认知互信息、分支差异与记录风险，并定位可疑窗口对应的信号片段。
- 查看后端返回的 `ACCEPT` / `HUMAN_REVIEW` 最终动作，以及自动重评估的触发规则和证据。
- 在本机保存历史记录、比较多次诊断，并导出完整 JSON。

这是上传触发的批量诊断，不是连续传感器流。工作站默认不长期保存原始波形；如需跨会话查看波形，请在界面选择本地保留策略。具体限制见[前端验收报告](showcase/FRONTEND_COMPLETION_REPORT.md)。

## 目录

- `windgear/`、`scripts/`、`configs/`：基础模型、训练和评价代码。
- `001/`–`023/`：早期实验阶段与历史结果。
- `phase2_5_hier_soip/`：层级物理分类和记录级聚合研究。
- `phase3_unified_diagnosis/`：冻结基线及原始信号推理。
- `phase4_targeted_repair/`：针对性修复与 v2 模型包。
- `FINAL_RESEARCH_STAGE/`：最终后端适配器、接口契约和验证资料。
- `showcase/`：Streamlit 诊断工作站及测试。

原始大体量 `.MAT` 文件、可再生特征缓存和本机诊断历史不提交 Git。`model_bundle_v2` 中的小型冻结权重、配置与指纹清单随代码保存；若自行替换模型文件，必须重新核对清单哈希。

# WindGear AI 前端改造报告

日期：2026-12-11。范围仅为 `showcase/`；研究代码、检查点和实验输出没有修改。

## 1. 原实现审计与备份

原前端为 Streamlit 单文件 `app.py`，定位为答辩展示。它有六个内容页，固定的早期阶段图表、M5 实时演示与答辩问答；随后新增了一个 Phase 2.5 汇总回放页，但整体导航和文案仍偏答辩流程。部分图表来自较早的 021 协议，容易与 Phase 2.5 最新结果混读。

改造前的 `app.py` 已备份到 `archive/app_before_platform_redesign.py`。仍沿用**原入口 `app.py` 和 `run.py`**，没有建立第二套并行前端。

## 2. 产品信息架构与视觉系统

新定位：**WindGear AI — Trustworthy Gearbox Intelligence**。七页按用户任务组织：

1. 项目概览：工程问题、E1 分类 / E2 不确定性 / E3 记录级决策，以及从振动到决策的工作流。
2. 研究与技术：CAResNet → 024/025 → 026/027 → Phase 2.5 的动机、方法和状态。
3. 实验结果：按来源、协议、尺度、模型、划分和指标筛选；包含 E1、E2、E3 校准、E3 记录聚合、尺度对照。
4. 系统架构：输入、波形/物理分支、层级融合、混合不确定性、节点校准、记录聚合及 Agent 接口。
5. 诊断工作台：保留旧 M5 的本地实时推理。
6. 智能体决策：读取 Phase 2.5 的 E3 历史实验产物。
7. 文档资源：检索 Phase 2.5 方法与结果文档、数据说明和使用说明。

视觉系统以深蓝导航、青色强调和浅色内容区为主；采用统一的页首标签、标题、说明、交互筛选和证据注释。Plotly 用于可交互的波形、柱图、记录熵分布、不确定性曲线与概率热力图。桌面和窄屏均生成了验收截图。

## 3. 数据来源与科学口径

| 区域 | 实际来源 | 评价单位及限制 |
| --- | --- | --- |
| 首页 E1 准确率 | `phase2_5_hier_soip/outputs/e3_calibration_compare.csv` 中 `node_wise_no_bias / test` | Test 窗口级；Condition-2 结果属于探索性。 |
| E1/E2/E3 实验筛选 | `phase2_5_hier_soip/outputs/e1_classification.csv`、`e2_uncertainty_5seed.csv`、`e3_calibration_compare.csv`、`e3_record_aggregation.csv` | 页面保留模型、协议、尺度、划分及原始字段；E3 记录聚合单独按原文件展示。 |
| 尺度对照 | `full_data_study/outputs/scale_ladder/summary.csv` | 300、1000、2000、4000、all_valid；不能将窗口当作独立工件。 |
| 智能体统计 | `e3_agent_interface_audit.csv` | 历史结果回放。复测建议与最终接受/审核率可能重叠；没有逐记录最终动作标签。 |
| 在线诊断 | `showcase/assets/model/caresnet_ud_m5_best.pt` | **历史 M5 演示模型**；不是实时 Phase 2.5 Hier-SOIP。 |

首页从 `e2_uncertainty_5seed.csv` 读取 `E1_SP_ridge_g005 / hybrid_plus_mc / all_valid / native_scale / test` 的 SNR_z AURC（当前为 `0.0021`）；它是错误排序/风险指标，不是分类准确率或校准后的故障概率。40–55 Hz 封存验证未完成，同一试验台/工件的 Test OOD 不等于跨工件验证。

## 4. 功能与工程变化

- `app.py` 直接承载新七页导航；`run.py` 仍启动该原入口，并将系统环境的可用依赖优先于旧 `.pylibs`，修复本机启动时 NumPy/Pandas 被旧路径遮蔽的问题。
- `requirements.txt` 增加 Plotly。大文件上传上限为 512 MB；`.npy` 禁止 pickle，`.MAT` 通过临时文件读取并清理；检查输入长度、维度和有限值。
- M5 模型通过 `st.cache_resource` 缓存，CSV/JSON 通过 `st.cache_data` 读取；缺失实验产物时展示明确提示。
- 诊断结果保留五类概率、逐窗熵及可用的不确定性分解、热力图、记录结果和 JSON 下载。
- Agent 页只展示已保存的聚合统计和逐记录证据，不根据汇总率伪造每条记录的 ACCEPT / REASSESS / HUMAN_REVIEW 动作。

## 5. 实际验收

使用 `python showcase/run.py --port 8502` 启动真实服务，健康检查成功。`qa_browser.py` 调用本机 Chrome，完成：七页导航、Phase 2.5 E1/E2/E3 结果切换、M5 内置示例推理、`.npy` 上传推理、`.MAT` 上传推理、JSON 实际下载、窄屏截图；所有页面未出现 Streamlit 异常。截图位于 `showcase/screenshots/`。另通过 Python 编译检查。

浏览器验收使用一段合成 `.MAT` 测试**文件读取与推理链路**，不用于评价模型正确率。示例诊断使用打包的真实信号。

## 6. 已知限制与下一步

1. Phase 2.5 目前是实验产物回放，尚无上传新记录后的实时完整推理服务；不能宣传为已部署智能体。
2. E3 产物没有逐记录最终动作标签，页面只能展示汇总动作率及逐记录风险证据。
3. 页面需进一步把运行 ID、检查点哈希和阈值来源整理成统一的结构化元数据；源 CSV 不具备的字段没有补造。
4. 需要封存的 40–55 Hz 验证和多工件/多试验台数据，才能评估超出当前单试验台的泛化。
5. 本轮浏览器测试覆盖桌面和 390px 窄屏；其他浏览器、屏幕阅读器与公开部署环境尚未验收。

后续实时 Agent 可复用“诊断工作台”和“智能体决策”两页的输入/证据结构，但必须先提供经过验证的 Phase 2.5 推理接口、逐记录动作及决策溯源。

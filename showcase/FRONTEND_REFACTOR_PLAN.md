# WindGear 前端增量重构方案（`FRONTEND_REFACTOR_PLAN.md`）

## 1. 现有 `showcase/` 代码全面审计

### 1.1 现有模块盘点与运行状态

| 模块 | 当前职责 | 审计状态 |
|---|---|---|
| `showcase/run.py` | 启动脚本，检查 `streamlit`/`numpy`/`pandas`/`plotly`/`torch`，探测端口并拉起 Streamlit | **可复用但需小修**：当前仍校验旧 M5 `defense.json` 与 `caresnet_ud_m5_best.pt`，未校验 `phase4_targeted_repair/model_bundle_v2/artifact_manifest.json`。 |
| `showcase/app.py` | 平台壳层、CSS 样式、侧边栏导航（7 页）、历史研究成果页 | **存在界面拼接断层**：第 312–316 行先从 `operational_ui.py` 导入全部页面，再用 `final_workspace.py` 覆盖 `诊断工作台`/`智能 Agent`/`诊断历史`，导致其余页面与已接入的 `v2.1.0` 后端脱节。 |
| `showcase/final_workspace.py` | 接入 `WindGearBackendAdapter` 的原始信号上传、推理与简易展示 | **核心保留并拆解升级**：真实调用 `WindGearBackendAdapter.diagnose_file`，但存在每次滑块拖动都重载整段 462 MB `.MAT`、泄漏 `NamedTemporaryFile`、仅对 widget `speed > 35` 告警而非报告字段、无 SQLite 索引/对比/趋势、Agent 与历史页仅裸印 `st.json` 等问题。 |
| `showcase/operational_ui.py` | 旧 M5 平台页面与基础信号/频谱/回放组件 | **保留文件不动（保障 `test_operational.py`），抽取信号图与频谱思路**：其 `warnings` 页面假定 `warnings` 为字典列表，而 `v2` 后端返回字符串告警列表；其 `monitoring` 回放旧 Phase 2.5 CSV。 |
| `showcase/diagnosis_platform.py` | 旧 M5 `TaskManager` 与适配器占位 (`HierSOIPAdapter.available() == False`) | **不用于 v2 主线**：继续保留以维护旧回归测试，主工作站全面切换至 `WindGearBackendAdapter v2.1.0`。 |
| `FINAL_RESEARCH_STAGE/windgear_backend_adapter.py` | `WindGearBackendAdapter v2.1.0`（封装 `WindGearDiagnosticEngineV2 v2.0.0`） | **冻结且功能完整**：实测支持 `.mat`/`.npy`/`.npz`/`.csv`，返回完整 `schema_version="1.0.0"`、`signal_quality`、`branch_comparison`、`window_predictions`、`predictive_uncertainty`、`parameter_uncertainty`、`record_risk`、`decision_evidence`、`agent_action`。 |

### 1.2 依赖与测试环境核查结果
在 `C:\Users\34748\anaconda3\python.exe`（Python `3.14.6`）下已实测：
- `streamlit 1.58.0`、`plotly 6.7.0`、`matplotlib 3.11.0`、`scipy 1.18.0`、`torch 2.11.0+cu128`（RTX 5060 GPU）、`sklearn 1.9.0`、`pandas 3.0.3`、`numpy 2.4.6`、`sqlite3`、`playwright`（配本机 Chrome）均已就绪。

---

## 2. 目标六页工作站架构与共享数据流

### 2.1 唯一真相源与共享数据流
```text
原始文件 (.MAT/.NPY/.NPZ/.CSV) + 转速/采样率/通道/存储策略
  → backend_service.validate_inputs()           # 前端前置显式校验
  → WindGearBackendAdapter.diagnose_file()      # 唯一神经+物理+分层不确定性+Policy v2 引擎
  → InferenceReport (v1.0.0 / v2.0.0 / v2.1.0)  # 保持后端原始字段原封不动
  → report_store.save_diagnosis()               # 独立附着 frontend_metadata & human_review，写入 SQLite + JSON
  → 六个工作区共享读取 active_record / history_db（禁止任何页面自行计算或篡改概率/阈值）
```

### 2.2 六个功能工作区职责
1. **Page 1 · 诊断总览（`Diagnostic Dashboard`）**：基于真实 SQLite 记录统计总记录数、故障分布、近期结果、触发 16 转重评估的记录、待人工复核（`HUMAN_REVIEW`）队列及模型/GPU 状态；**严禁捏造实时设备采集状态**。
2. **Page 2 · 在线诊断（`Online Diagnosis`）**：保留 `.MAT`/`.NPY`/`.NPZ`/`.CSV` 上传与本机验证文件直读（明确标注批处理），配置转速、采样率、双通道与文件保留策略，执行真实后端推理并展示五类概率、记录级不确定性、`ACCEPT / REASSESS / HUMAN_REVIEW` 决策及各阶段推理耗时。
3. **Page 3 · 信号分析（`Signal Analysis`，高优先级）**：基于后端返回的 `window_starts` 与 `window_length=4096` 实现严格窗口-信号对齐联动——展示原始双通道总览波形、时域质量统计、FFT 振幅谱与 Welch PSD（及有转速条件下的包络阶次谱）、五类逐窗概率热图、不确定性轨迹（`H`, `U_epi`, `SNR_z`），并支持高风险/高熵/低 SNR 可疑窗口一键跳转联动检视。
4. **Page 4 · 可信度与智能体（`Trustworthiness & Agent`）**：展示校准五类概率、波形 `W5` 与物理节点概率、预测熵 $H_r$、认知互信息 $U_{\text{epi}, r}$（并明确标注 `aleatoric = null` 非可辨识）、最小边界对数信噪比 $\text{SNR}_z$、分支分歧（$D_{\text{JS}}, \Delta G_1$）、仅作参考的分布距离、信号质量、记录级风险 $R_{\text{acc}, q90}$、完整触发规则链（`R0 / R1 / R2A–R2D / G1 / G2`）、`ACCEPT / REASSESS / HUMAN_REVIEW` 三态解释与人工复核标注（持久化存储，不覆盖模型结论）。
5. **Page 5 · 诊断历史（`Diagnostic History`）**：SQLite 元数据检索与多条件筛选、历史报告检索回载、多条诊断对比、历史不确定性与决策趋势图、完整结构化 JSON 导出，以及显式文件保留策略。
6. **Page 6 · 模型与系统（`Model & System`）**：实时读取 `artifact_manifest.json`、`model_config_v2.json`、`calibration_v2.json`、`policy_config_v2.json`，展示模型/适配器/校准版本与 SHA-256 指纹、支持格式与输入约束、适用工况（20–35 Hz）、40–55 Hz 实验性高转速警示及已知系统局限性。

---

## 3. 分阶段增量实施与验收门控

| 阶段 | 核心产出 | 验收门控 |
|---|---|---|
| **Stage A** | `showcase/run.py` 修复、`showcase/workstation/report_store.py` (SQLite)、`showcase/workstation/backend_service.py`（单例适配器+信号内存缓存） | `test_stage_a_backend.py` 在 `W2_25_10s_real.npy`、`W2_25.MAT`、`R2_45.MAT` 及非法输入上与 `WindGearBackendAdapter` 精确对齐 |
| **Stage B** | `showcase/workstation/charts.py`、`online_diagnosis.py`、`signal_analysis.py`（联动窗口+FFT/PSD+热图+不确定性轨迹） | `test_stage_b_signal.py` 验证真实窗口起止点切片对齐、频谱轴范围、图表生成与未保留信号优雅降级 |
| **Stage C** | `trustworthiness_agent.py`、`diagnostic_history.py`（检索、对比、趋势、人工复核、JSON 导出） | `test_stage_c_history.py` 验证 SQLite 持久化、筛选、多运行对比、复核不篡改后端字段与导出完整性 |
| **Stage D** | `dashboard.py`、`model_system.py`、`showcase/app.py` 集成、全六页 Playwright 真实浏览器端到端验收与截图 | `pytest showcase/tests/ -q` 全绿 + Playwright 真实浏览器跑通 6 页及在线推理并零异常截图 |

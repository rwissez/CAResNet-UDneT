# WindGear 智能诊断工作站最终验收报告 (`FRONTEND_FINAL_ACCEPTANCE.md`)

**验收状态**：PASSED（已冻结前端演示版本，可用于科研项目结题与 PPT 汇报）  
**验收分辨率与环境**：`1600×960` 无头 Chromium (`Playwright`) · `Windows` · `Python 3.14.6` · `PyTorch 2.11.0+cu128` · `NVIDIA GeForce RTX 5060 Laptop GPU` · `Streamlit 1.58.0` · `Plotly 6.7.0`

---

## 1. 最终应用启动命令

```powershell
python showcase/run.py --port 8502
```

访问地址：`http://127.0.0.1:8502`

---

## 2. 本阶段新增与修改文件清单

所有修改严格限定在 `showcase/` 目录内，未改动任何冻结研究代码或模型检查点。

| 文件 | 变更性质 | 核心作用 |
|---|---|---|
| `showcase/workstation/backend_service.py` | 修改 | 新增 `@st.cache_resource` 模型适配器缓存并保留 CLI/pytest 回退；增加加载/推理阶段 stderr 耗时日志 |
| `showcase/workstation/pages/online_diagnosis.py` | 修改 | 有活动报告时优先在首屏呈现诊断结论、概率、不确定性与证据并将输入区折叠；为转速/采样率控件增加样本作用域 `key`；显式输出 `[HIGH_SPEED_EXPERIMENTAL_REGIME]` 警示 |
| `showcase/workstation/pages/signal_analysis.py` | 修改 | 修复“跳转最大预测熵/认知互信息/最小 SNR_z 窗口”按钮与 `st.slider` 状态同步回调；将联动波形+时域对照+FFT/PSD 频谱前置为核心视觉中心 |
| `showcase/workstation/pages/trustworthiness_agent.py` | 修改 | 将原始 JSON 堆砌重构为“四维因果归因解析表 + 8转 vs 16转重评估真实数值对照表”；将原始证据 JSON 收纳进折叠区 |
| `showcase/workstation/pages/dashboard.py` | 修改 | 将数据表英文字段重命名为紧凑中文列头与格式化数值，消除桌面宽度下的列截断 |
| `showcase/workstation/pages/diagnostic_history.py` | 修改 | 统一中文列头与多运行对比视图列格式 |
| `showcase/workstation/pages/model_system.py` | 修改 | 主视图改为结构化模型/校准/策略配置表与 SHA-256 清单，原始 JSON 收纳至折叠区 |
| `showcase/tests/run_final_acceptance.py` | 新增 | `1600×960` 端口 `8502` 全流程验收脚本（异常转速拦截 + 3 条真实文件推理 + 6 页交互与截图固化） |
| `showcase/screenshots_final/01_dashboard.png` .. `06_model_system.png` | 新增 | 最终定版 6 页全分辨率应用截图 |
| `showcase/FRONTEND_COMPLETION_REPORT.md` | 更新 | 同步 Stage A–D 与最终 P1 修复及最终截图路径 |

---

## 3. 最终实测结果（全部于末次代码编辑后重新执行通过）

### 3.1 单元测试与兼容性检查
1. `pytest showcase/tests/ -v`：**7 passed in 54.90s**
   - 依赖检查、模型包 SHA-256 校验、`W2_25_10s_real.npy` / `W2_25.MAT` / `R2_45.MAT` 与官方金标 JSON 概率误差 `< 1e-4` 对齐、7 类异常输入拦截、窗口信号切片对齐与图表生成、SQLite 持久化与 JSON 导出全部通过。
2. `python showcase/test_operational.py`：**通过**（`state="COMPLETED"`, `windows=200`, `prediction="wear"`, `action="ACCEPT"`, `processing_time=0.7461 s`）。

### 3.2 端口 `8502` 完整工作流端到端验收 (`showcase/tests/run_final_acceptance.py`)
- **输入异常拦截验证**：设置 `speed_hz = 0` 后界面即时弹出 `必须提供大于 0 的转速 speed_hz` 并禁用“执行真实后端诊断”按钮。
- **3 条真实信号推理与 SQLite 落库实测记录**：

| `run_id` | 文件 | 转速 | 窗数 | 最终诊断 (主概率) | 初始动作 → 16转重评估 → 最终动作 | $H_r$ | $U_{\text{epi}, r}$ | $\text{SNR}_{z,q10}$ | $R_{\text{acc}, q90}$ | 后端耗时 / UI总耗时 | 进程 RSS 内存 | 人工复核状态 |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `3e63ec3b-7f1` | `W2_25_10s_real.npy` | `25.0 Hz` | `233` | `wear` (`0.9569`) | `REASSESS` → `是` → `ACCEPT` | `0.18818` | `0.068438` | `0.2695` | `0.5118` | `0.695 s` / `4.70 s` | `1263.3 MB` | `NOT_REQUIRED` |
| `726bf063-430` | `W2_25.MAT` | `25.0 Hz` | `7055` | `wear` (`0.9629`) | `REASSESS` → `是` → `ACCEPT` | `0.16533` | `0.059236` | `0.3152` | `0.4038` | `5.301 s` / `25.58 s` | `1381.5 MB` | `REVIEWED` |
| `67651e53-76b` | `R2_45.MAT` | `45.0 Hz` | `7071` | `root_crack` (`0.8945`) | `REASSESS` → `是` → `ACCEPT` | `0.41094` | `0.102412` | `0.4330` | `1.2956` | `5.181 s` / `24.09 s` | `1492.0 MB` | `NOT_REQUIRED` |

- **Page 3 联动信号分析实测**：切换至 `W2_25.MAT` 后点击“跳转最大预测熵窗口”，滑块由 `0` 精确跳至 `#922 @ 39.339 s`（`H=1.20125`、`U_epi=0.240762`、`SNR_z=0.2516`），页面成功渲染 **7 张 Plotly 交互图表**（含全记录高亮区间、4096 点波形切片、FFT 幅值谱及 Hilbert 包络阶次谱、概率热力图、不确定性轨迹）。
- **Page 4 可信度与智能体决策实测**：显式呈现 `偶然不确定性 = null (不可辨识)`、Policy v2 规则链与 `8转初始 (H_r=0.81486, U_epi_r=0.040334, R_acc_q90=2.1175) → 16转重评估 (H_r=0.16533, U_epi_r=0.059236, R_acc_q90=0.4038)` 改善轨迹，提交工程师复核标注写入 SQLite 并确认原模型结论未被篡改。
- **Page 5 & Page 6 & Page 1 实测**：历史表 3 条完整可见；点击导出真实下载完整 JSON（包含 `backend_report`、`frontend_metadata`、`human_review`）；系统页完整展示 `v2.0.0`、`v2.1.0 / v1.0.0` 与 `>35 Hz` 实验工况声明；总览页指标精确显示 `['3', '3', '0', '1', 'v2.0.0 · CUDA']`。全程 **0 个 Streamlit 异常**、**0 个浏览器 JS `pageerror`**。

---

## 4. 最终 6 页应用截图（`showcase/screenshots_final/`）

- [01_dashboard.png](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/showcase/screenshots_final/01_dashboard.png)
- [02_online_diagnosis.png](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/showcase/screenshots_final/02_online_diagnosis.png)
- [03_signal_analysis.png](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/showcase/screenshots_final/03_signal_analysis.png)
- [04_trustworthiness_agent.png](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/showcase/screenshots_final/04_trustworthiness_agent.png)
- [05_diagnostic_history.png](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/showcase/screenshots_final/05_diagnostic_history.png)
- [06_model_system.png](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/showcase/screenshots_final/06_model_system.png)

---

## 5. 已知局限性

1. 仅支持离线振动文件（`.MAT / .NPY / .NPZ / .CSV`）批处理推理，不具备实时硬件连续采集流接口。
2. 需手动输入大于 `0` 的转速 `speed_hz`，无键相脉冲自动转速提取。
3. 物理分支运动学阶次硬编码于 WT-Planetary 行星齿轮箱与 `400–6300 Hz` 滤波带（采样率须 `> 12600 Hz`），不可直接跨试验台迁移。
4. `> 35 Hz`（如 `40–55 Hz`）工况标记为 `HIGH_SPEED_EXPERIMENTAL_REGIME`，属探索性后验修补区间，不能作为无人值守放行依据。
5. 单标签交叉熵监督下真偶然不确定性不可辨识，前端严格透传 `aleatoric = null`。
6. `COST` 与 `C_REVIEW=1.5` 等风险阈值采用研究设定代价矩阵。

---

## 6. 冻结后端完整性确认与版本冻结声明

经执行：
```powershell
git status --short phase4_targeted_repair FINAL_RESEARCH_STAGE phase3_unified_diagnosis 024 025 026 027 showcase/
```
返回结果确认 `phase4_targeted_repair/`、`FINAL_RESEARCH_STAGE/`、`phase3_unified_diagnosis/` 及 `024–027/` 目录下**无任何文件被修改**；所有 `showcase/` 变动仅限于前端展示层、服务包装层、验收测试脚本与文档交付物。

至此，WindGear 智能诊断工作站前端版本正式**冻结归档**，可直接用于项目结题汇报与 PPT 演示材料制作。

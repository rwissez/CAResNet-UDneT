"""Page 6: Model & System — frozen bundle identity, checkpoints, calibration, formats, limitations."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from workstation.backend_service import get_system_metadata
from workstation.report_store import ReportStore


def render(store: ReportStore) -> None:
    st.title("模型与系统 (Model & System)")
    st.caption("冻结研究模型包 `model_bundle_v2`、校准版本、输入约束、适用工况及已知系统局限性")

    meta = get_system_metadata()
    cal_cfg = meta["calibration_config"]
    pol_cfg = meta["policy_config"]
    mod_cfg = meta["model_config"]
    artifacts = meta["manifest"].get("artifacts", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("模型包版本", f"v{meta['bundle_version']}")
    c2.metric("适配器 / Schema", f"v{meta['adapter_version']} / v{meta['schema_version']}")
    c3.metric("计算设备", meta["compute_device"])
    c4.metric("PyTorch 版本", meta["torch_version"])

    st.warning(
        "**高转速实验性工况边界声明**：系统标定基于 WT-Planetary 台架 `20–35 Hz` 源域训练与 Condition-2 `20 Hz` 校准。"
        "输入转速 **> 35 Hz**（如 `40–55 Hz`）的诊断结果将显式标注 `HIGH_SPEED_EXPERIMENTAL_REGIME`，属于后验修复评估区间，不可作为无人值守运行自动放行依据。"
    )

    tab_ckpt, tab_cal, tab_req, tab_lim = st.tabs([
        "模型与检查点指纹 (SHA-256)",
        "校准与 Agent 策略配置",
        "支持格式与输入约束",
        "适用工况与已知局限",
    ])

    with tab_ckpt:
        st.write(f"冻结模型目录：`{meta['bundle_dir']}`")
        mod_rows = [{"配置项": k, "数值": str(v)} for k, v in mod_cfg.items()]
        st.dataframe(pd.DataFrame(mod_rows), hide_index=True, width="stretch")
        st.markdown("**冻结模型包产物校验清单 (SHA-256)**")
        rows = [{"文件名": k, "字节数": v["bytes"], "SHA-256 指纹": v["sha256"]} for k, v in artifacts.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with st.expander("查看原始 model_config_v2.json", expanded=False):
            st.json(mod_cfg)

    with tab_cal:
        st.markdown("**节点级温度校准参数 (`calibration_v2.json`)**")
        cal_rows = [{"校准参数": k, "数值": str(v)} for k, v in cal_cfg.items()]
        st.dataframe(pd.DataFrame(cal_rows), hide_index=True, width="stretch")
        st.markdown("**保守成本感知策略阈值 (`policy_config_v2.json`)**")
        pol_rows = [{"策略参数": k, "设定值": str(v)} for k, v in pol_cfg.items()]
        st.dataframe(pd.DataFrame(pol_rows), hide_index=True, width="stretch")
        with st.expander("查看原始 calibration_v2.json 与 policy_config_v2.json", expanded=False):
            st.json({"calibration_v2": cal_cfg, "policy_config_v2": pol_cfg})

    with tab_req:
        st.markdown(
            """
            - **支持格式**：`.MAT`（自动尝试读取 `Data` 与 `SampleRate`）、`.NPY`、`.NPZ`、`.CSV` / `.TXT`。
            - **最低信号维度**：二维多通道信号 `[T, >=2]` 或 `[>=2, T]`，至少包含 **2 个不同**振动通道（`CH0`, `CH1`），且每条记录不少于 `max(4096, ceil(8 * fs / speed_hz))` 个有效样本点。
            - **采样率下限**：必须严格大于 `12,600 Hz`（对应 `400–6300 Hz` 三频带包络滤波奈奎斯特上限；WT-Planetary 基准为 `48,000 Hz`）。
            - **转速要求**：必须输入正数转速 `speed_hz > 0`；当前引擎**不支持**从无键相原始振动中反推转速。
            - **信号质量硬拦截**：自动拒绝包含 `NaN/Inf` 或零方差（平直断线）通道的输入，避免产生无效决策。
            """
        )

    with tab_lim:
        st.markdown(
            """
            1. **批处理 vs 实时流**：当前仅支持离线批处理文件/内存数组推理，不宣称持续实时在线流监控。
            2. **单试验台与行星齿轮箱运动学依赖**：阶次特征硬编码了 WT-Planetary 行星架 (`0.21875X`) 与太阳轮故障 (`3.125X`) 运动学及 `400–6300 Hz` 滤波带，不直接适用于平行轴齿轮箱（如 `MCC5-THU 12.8 kHz`）或未经标定的外部设备。
            3. **偶然不确定性为 `null`**：单标签硬交叉熵下无法辨识真偶然不确定性，后端显式返回 `aleatoric_conditional_entropy_null: null`。
            4. **假设工程代价矩阵**：`COST` 矩阵、`C_REVIEW=1.5` 与 `C_REASSESS=0.25` 为研究设定工程代价，非实际现场维修账单。
            5. **数据留存与隐私**：本地 SQLite (`showcase/runtime/windgear_history.db`) 默认只存储结构化报告 JSON；仅当用户显式勾选 `retain_local` 时才复制保留原始波形。
            """
        )

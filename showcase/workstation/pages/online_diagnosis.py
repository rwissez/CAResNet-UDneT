"""Page 2: Online Diagnosis — validated batch upload/selection & real backend v2 inference."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from workstation import ACTION_COLORS, CLASS_LABELS_ZH, CLASSES
from workstation.backend_service import (
    list_verified_local_samples,
    run_diagnosis_from_file,
    validate_inputs,
)
from workstation.charts import fig_class_probabilities
from workstation.report_store import (
    ReportStore,
    STORAGE_DISCARD,
    STORAGE_RETAIN_LOCAL,
    json_default,
)


def render(store: ReportStore) -> None:
    st.title("在线诊断 (Online Diagnosis)")
    st.caption("批处理振动文件上传与校验 → 真实 WindGear v2.0.0 神经+物理融合引擎推理 → 结构化诊断报告")

    st.info(
        "当前运行模式为**离线文件批处理推理**（非实时硬件流采集）。所有分类概率、不确定性与智能体决策均由冻结后端引擎实时计算。"
    )

    active_id = st.session_state.get("active_run_id")
    active_record = store.get_record(active_id) if active_id else None

    if active_record:
        rep = active_record["backend_report"]
        pred = rep["predicted_class"]
        action = rep["agent_action"]
        pu = rep["predictive_uncertainty"]
        pau = rep["parameter_uncertainty"]
        rk = rep["record_risk"]
        pt = rep["processing_time"]
        de = rep["decision_evidence"]
        inp = rep["input_metadata"]
        bc = rep.get("branch_comparison", {})
        top_prob = float(rep["record_probabilities"].get(pred, 0.0))

        st.subheader(f"当前活动诊断结论：{active_record['frontend_metadata']['upload_name']} (`{active_record['run_id']}`)")

        if float(inp.get("rotational_speed_hz", 0.0)) > 35.0 or "HIGH_SPEED_EXPERIMENTAL_REGIME" in rep.get("warnings", []):
            st.warning(
                f"高转速实验性工况警示 `[HIGH_SPEED_EXPERIMENTAL_REGIME]`：当前转速 `{inp.get('rotational_speed_hz')} Hz > 35 Hz` (`{inp.get('speed_regime_status')}`)，仅限研究评估，不得作为无人值守运行自动放行依据。"
            )

        act_color = ACTION_COLORS.get(action, "#334155")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("最终故障诊断", CLASS_LABELS_ZH.get(pred, pred), f"后验概率 {top_prob:.1%}")
        k2.markdown(
            f"<div style='padding:8px 12px;border-radius:8px;background:{act_color}18;border:1px solid {act_color};'>"
            f"<div style='font-size:12px;color:#475569;'>Agent 最终决策</div>"
            f"<div style='font-size:20px;font-weight:700;color:{act_color};'>{action}</div>"
            f"<div style='font-size:11px;color:#475569;'>初始动作: {de.get('selected_action')} · 重评估: {'是' if de.get('reassessment_executed') else '否'}</div></div>",
            unsafe_allow_html=True,
        )
        k3.metric("记录预测熵 H_r", f"{pu['record_entropy_H_r']:.4f}", f"窗均值 {pu['window_entropy_mean']:.4f}")
        k4.metric("认知互信息 U_epi", f"{pau['record_epistemic_mi_U_epi_r']:.5f}", f"SNR_z q10 = {pau['window_snr_z_q10']:.2f}")
        k5.metric("端到端总耗时", f"{pt['total_sec']:.2f} s", f"{rep['window_predictions']['n_windows']} 窗")

        w5_probs = bc.get("w5_record_probabilities")
        st.plotly_chart(fig_class_probabilities(rep["record_probabilities"], w5_probs=w5_probs), width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**关键决策证据摘要**")
            st.write(f"- 触发规则：`{', '.join(de.get('triggered_rules', []))}`")
            st.write(
                f"- 物理节点：`P(G1)={bc.get('physics_node_g1_coarse_prob', 0.0):.3f}`, "
                f"`P(W|BW)={bc.get('physics_node_wear_given_wb_prob', 0.0):.3f}` · "
                f"尾部代价 `R_q90={rk['epistemic_q90_cost_R_acc_q90']:.4f}` (阈值 `{rk['cost_review_threshold']}`)"
            )
            st.write(f"- 采样率 `{inp['sample_rate_hz']} Hz` · 时长 `{inp['duration_sec']} s` · 转速 `{inp['rotational_speed_hz']} Hz`")
        with c_right:
            st.markdown("**分阶段推理耗时明细**")
            st.dataframe(
                pd.DataFrame([
                    {"阶段": "切窗与标准化", "耗时 (s)": round(float(pt.get("windowing_sec", 0.0)), 3)},
                    {"阶段": "8转物理特征提取", "耗时 (s)": round(float(pt.get("physics_8rev_sec", 0.0)), 3)},
                    {"阶段": "波形与 MC Dropout", "耗时 (s)": round(float(pt.get("waveform_mc_sec", 0.0)), 3)},
                    {"阶段": "分层融合与风险评估", "耗时 (s)": round(float(pt.get("uncertainty_fusion_sec", 0.0)), 3)},
                    {"阶段": "16转物理重评估", "耗时 (s)": round(float(pt.get("reassessment_sec", 0.0)), 3)},
                    {"阶段": "总计", "耗时 (s)": round(float(pt.get("total_sec", 0.0)), 3)},
                ]),
                hide_index=True,
                width="stretch",
            )

        nav1, nav2, nav3 = st.columns(3)
        if nav1.button("进入信号分析与联动检视 →", width="stretch"):
            st.session_state.page = "3. 信号分析 (Signal Analysis)"
            st.rerun()
        if nav2.button("进入可信度与智能体决策 →", width="stretch"):
            st.session_state.page = "4. 可信度与智能体 (Trustworthiness & Agent)"
            st.rerun()
        nav3.download_button(
            "导出当前完整 JSON 报告",
            data=json.dumps(active_record, ensure_ascii=False, default=json_default, indent=2).encode("utf-8"),
            file_name=f"windgear_report_{active_record['run_id']}.json",
            mime="application/json",
            width="stretch",
        )
        st.divider()

    with st.expander("运行新诊断：信号输入配置与真实推理执行", expanded=active_record is None):
        col_cfg, col_help = st.columns([1.35, 1.0])
        with col_cfg:
            input_mode = st.radio(
                "1. 信号输入方式",
                ["选择本机验证样本（批处理文件）", "上传自定义振动文件 (.MAT / .NPY / .NPZ / .CSV)"],
                horizontal=True,
            )

            uploaded_obj = None
            selected_sample = None
            default_speed = 25.0
            default_fs = 48000
            source_type = "existing_local_file"
            upload_name = ""

            if input_mode.startswith("选择本机"):
                samples = list_verified_local_samples()
                if not samples:
                    st.warning("本机未检测到预置测试集样本，请切换至“上传自定义振动文件”。")
                    return
                selected_sample = st.selectbox("选择本地测试记录", samples, format_func=lambda item: item["label"])
                default_speed = float(selected_sample["speed_hz"])
                default_fs = int(selected_sample["sample_rate_hz"])
                upload_name = Path(selected_sample["path"]).name
                source_type = "existing_local_file"
            else:
                uploaded_obj = st.file_uploader("上传多通道振动文件", type=["mat", "npy", "npz", "csv", "txt"])
                source_type = "uploaded_file"
                if uploaded_obj is not None:
                    upload_name = uploaded_obj.name
                    if upload_name.lower().endswith(".mat"):
                        default_fs = 0

            param_scope = f"{source_type}_{upload_name or 'none'}"
            c1, c2 = st.columns(2)
            speed_hz = c1.number_input(
                "输入轴转速 speed_hz / Hz（必填 > 0）",
                min_value=0.0,
                max_value=300.0,
                value=default_speed,
                step=5.0,
                key=f"speed_in_{param_scope}",
            )
            sample_rate = c2.number_input(
                "采样率 sample_rate / Hz（MAT 填 0 可自动读取；NPY/CSV 必填）",
                min_value=0,
                max_value=500000,
                value=default_fs,
                step=1000,
                key=f"fs_in_{param_scope}",
            )

            c3, c4, c5 = st.columns(3)
            ch0 = int(c3.number_input("第一通道 (CH0)", min_value=0, max_value=15, value=0, step=1))
            ch1 = int(c4.number_input("第二通道 (CH1)", min_value=0, max_value=15, value=1, step=1))
            storage_choice = c5.selectbox(
                "原始波形保留策略",
                [STORAGE_DISCARD, STORAGE_RETAIN_LOCAL],
                format_func=lambda v: "仅本会话缓存 (不长期留盘)" if v == STORAGE_DISCARD else "留存本机供历史回看",
            )

        with col_help:
            st.markdown("#### 推理前参数与约束说明")
            st.markdown(
                "- **通道要求**：必须指定 **2 个不同**的振动通道；`[CH0, CH1]` 用于 60 维物理阶次特征，主通道 `CH0` 用于 1D CAResNet。\n"
                "- **转速要求**：本系统不支持从原始振动信号自动解码键相转速，必须手动输入真实转速。\n"
                "- **适用工况**：`20–35 Hz` 属于开发验证转速区间；`> 35 Hz`（如 `40–55 Hz`）将标记 `HIGH_SPEED_EXPERIMENTAL_REGIME` 告警。\n"
                "- **信号质量检查**：自动拦截含 `NaN/Inf`、零方差平直通道或采样率低于 `12,600 Hz` 的输入。"
            )

        val_err = None
        if not upload_name:
            val_err = "请先上传或选择一份振动文件。"
        else:
            try:
                validate_inputs(upload_name, float(speed_hz), int(sample_rate) if sample_rate > 0 else None, ch0, ch1)
            except ValueError as exc:
                val_err = str(exc)

        if val_err:
            st.warning(f"参数校验未通过：{val_err}")

        run_clicked = st.button("执行真实后端诊断", type="primary", disabled=val_err is not None)

        if run_clicked:
            tmp_path: Path | None = None
            try:
                if uploaded_obj is not None:
                    with tempfile.NamedTemporaryFile(suffix=Path(upload_name).suffix, delete=False) as tf:
                        tf.write(uploaded_obj.getvalue())
                        tmp_path = Path(tf.name)
                    target_path = tmp_path
                else:
                    target_path = Path(selected_sample["path"])

                prog_bar = st.progress(0.05, text="正在校验并加载原始振动记录...")
                stage_map = {
                    "windowing": (0.20, "正在切分 4096/2048 波形窗..."),
                    "physics_progress": (0.45, "正在提取 8 转 60 维包络阶次物理特征..."),
                    "waveform_progress": (0.68, "正在运行 CAResNet 与 GAP+GMP MC Dropout..."),
                    "uncertainty_fusion": (0.82, "正在传播分层参数后验并计算记录风险..."),
                    "reassessment": (0.90, "触发策略规则：正在自动执行 16 转物理重评估..."),
                    "completed": (1.0, "后端诊断与持久化完成"),
                }

                def _on_progress(ev: dict) -> None:
                    st_name = str(ev.get("stage", ""))
                    if st_name in stage_map:
                        pct, msg = stage_map[st_name]
                        prog_bar.progress(pct, text=msg)

                record, _ = run_diagnosis_from_file(
                    file_path=target_path,
                    upload_name=upload_name,
                    source_type=source_type,
                    speed_hz=float(speed_hz),
                    sample_rate=int(sample_rate) if sample_rate > 0 else None,
                    channel_map=(ch0, ch1),
                    m_samples=128,
                    seed=0,
                    storage_policy=storage_choice,
                    store=store,
                    progress_cb=_on_progress,
                )
                st.session_state.active_run_id = record["run_id"]
                st.session_state.selected_win_idx = 0
                st.rerun()
            except Exception as exc:
                st.error(f"后端推理失败：{exc}")
                return
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)

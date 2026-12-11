"""Page 1: Diagnostic Dashboard — real SQLite records, fault/decision breakdown, system health."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from workstation.backend_service import get_system_metadata
from workstation.charts import fig_fault_distribution
from workstation.report_store import ReportStore


def render(store: ReportStore) -> None:
    st.title("诊断总览 (Diagnostic Dashboard)")
    st.caption("基于本地 SQLite 真实历史诊断记录与冻结模型状态；无硬件直连传感器时绝不伪造实时采集流")

    summary = store.dashboard_summary()
    sys_meta = get_system_metadata()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("累计诊断记录", summary["total_records"])
    k2.metric("16转重评估触发", summary["reassessed_count"])
    k3.metric("待人工复核 (Pending)", summary["pending_review_count"])
    k4.metric("高转速实验记录 (>35Hz)", summary["high_speed_count"])
    k5.metric(
        "后端引擎状态",
        f"v{sys_meta['bundle_version']} · {'CUDA' if sys_meta['cuda_available'] else 'CPU'}",
        sys_meta["compute_device"][:28],
    )

    if summary["total_records"] == 0:
        st.info("本地 SQLite 历史库尚无诊断记录。请点击下方按钮前往“在线诊断”运行第一条真实振动记录。")
        if st.button("前往在线诊断工作台 →", type="primary"):
            st.session_state.page = "2. 在线诊断 (Online Diagnosis)"
            st.rerun()
        return

    st.plotly_chart(
        fig_fault_distribution(summary["fault_counts"], summary["action_counts"]),
        width="stretch",
    )

    c1, c2 = st.columns([1.45, 1.0])
    with c1:
        st.subheader("近期诊断结果")
        rec_df = summary["recent_df"].copy()
        rec_view = pd.DataFrame({
            "报告ID": rec_df["run_id"],
            "时间": rec_df["created_utc"].astype(str).str.slice(0, 16).str.replace("T", " "),
            "文件名": rec_df["upload_name"],
            "转速(Hz)": rec_df["rotational_speed_hz"].map(lambda x: round(float(x), 1)),
            "诊断故障": rec_df["predicted_class"],
            "最终决策": rec_df["final_action"],
            "重评估": rec_df["reassessment_executed"].map(lambda x: "是" if bool(x) else "否"),
            "熵H_r": rec_df["record_entropy"].map(lambda x: round(float(x), 4)),
            "复核状态": rec_df["review_status"],
        })
        st.dataframe(rec_view, hide_index=True, width="stretch")

        jump_id = st.selectbox(
            "快速定位至活动工作区",
            rec_df["run_id"].tolist(),
            format_func=lambda rid: (
                lambda r: f"{r['upload_name']} · {r['predicted_class']} · {r['final_action']} ({rid})"
            )(rec_df[rec_df["run_id"] == rid].iloc[0]),
        )
        jb1, jb2 = st.columns(2)
        if jb1.button("打开信号联动分析 →", width="stretch"):
            st.session_state.active_run_id = jump_id
            st.session_state.selected_win_idx = 0
            st.session_state.page = "3. 信号分析 (Signal Analysis)"
            st.rerun()
        if jb2.button("打开可信度与 Agent 审查 →", width="stretch"):
            st.session_state.active_run_id = jump_id
            st.session_state.page = "4. 可信度与智能体 (Trustworthiness & Agent)"
            st.rerun()

    with c2:
        st.subheader("重评估与人工复核队列")
        hr_df = summary["human_review_df"]
        st.markdown(f"**HUMAN_REVIEW 升级记录 ({len(hr_df)})**")
        if hr_df.empty:
            st.caption("当前历史记录中无待人工复核的 HUMAN_REVIEW 案例。")
        else:
            st.dataframe(
                pd.DataFrame({
                    "报告ID": hr_df["run_id"],
                    "文件名": hr_df["upload_name"],
                    "诊断故障": hr_df["predicted_class"],
                    "复核状态": hr_df["review_status"],
                    "代价q90": hr_df["expected_cost_q90"].map(lambda x: round(float(x), 4)),
                }),
                hide_index=True,
                width="stretch",
            )

        re_df = summary["reassessed_df"]
        st.markdown(f"**16 转物理重评估记录 ({len(re_df)})**")
        if re_df.empty:
            st.caption("当前历史记录中暂无触发 16 转重评估的记录。")
        else:
            st.dataframe(
                pd.DataFrame({
                    "报告ID": re_df["run_id"],
                    "文件名": re_df["upload_name"],
                    "诊断故障": re_df["predicted_class"],
                    "最终决策": re_df["final_action"],
                    "转速(Hz)": re_df["rotational_speed_hz"].map(lambda x: round(float(x), 1)),
                }),
                hide_index=True,
                width="stretch",
            )

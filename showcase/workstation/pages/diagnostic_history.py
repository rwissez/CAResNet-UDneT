"""Page 5: Diagnostic History — SQLite search/filter, retrieval, comparison, trends, JSON export."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from workstation import CLASS_COLORS, CLASSES
from workstation.charts import fig_history_trends
from workstation.report_store import ReportStore, STORAGE_RETAIN_LOCAL


def render(store: ReportStore) -> None:
    st.title("诊断历史 (Diagnostic History)")
    st.caption("本地 SQLite 元数据索引与结构化报告档案：支持检索筛选、跨运行对比、不确定性趋势与完整 JSON 导出")

    # Search & filter controls
    f1, f2, f3, f4, f5 = st.columns([1.4, 1, 1, 1, 1])
    q = f1.text_input("关键词检索（文件名或 run_id）", value="")
    cls_filter = f2.selectbox("故障类别", ["ALL"] + list(CLASSES))
    act_filter = f3.selectbox("最终决策", ["ALL", "ACCEPT", "REASSESS", "HUMAN_REVIEW"])
    rev_filter = f4.selectbox("复核状态", ["ALL", "NOT_REQUIRED", "PENDING", "REVIEWED"])
    spd_filter = f5.selectbox("转速区间", ["ALL", "DEV_SPEED", "HIGH_SPEED"],
                              format_func=lambda v: {"ALL": "全部转速", "DEV_SPEED": "20–35 Hz 开发区", "HIGH_SPEED": ">35 Hz 实验区"}[v])

    df = store.list_records(
        search_text=q,
        predicted_class=cls_filter,
        final_action=act_filter,
        review_status=rev_filter,
        speed_regime=spd_filter,
        limit=500,
    )
    if df.empty:
        st.info("没有匹配的诊断历史记录。可前往“2. 在线诊断”运行一次推理，或放宽筛选条件。")
        return

    hist_view = pd.DataFrame({
        "报告ID": df["run_id"],
        "时间": df["created_utc"].astype(str).str.slice(0, 16).str.replace("T", " "),
        "文件名": df["upload_name"],
        "转速(Hz)": df["rotational_speed_hz"].map(lambda x: round(float(x), 1)),
        "窗数": df["n_windows"],
        "诊断故障": df["predicted_class"],
        "初始决策": df["initial_action"],
        "重评估": df["reassessment_executed"].map(lambda x: "是" if bool(x) else "否"),
        "最终决策": df["final_action"],
        "熵H_r": df["record_entropy"].map(lambda x: round(float(x), 4)),
        "互信息U_epi": df["record_epistemic_mi"].map(lambda x: round(float(x), 5)),
        "SNR_q10": df["window_snr_z_q10"].map(lambda x: round(float(x), 3)),
        "代价q90": df["expected_cost_q90"].map(lambda x: round(float(x), 4)),
        "复核": df["review_status"],
        "留存": df["storage_policy"],
    })
    st.dataframe(hist_view, hide_index=True, width="stretch")

    # Record inspection, loading & export
    st.subheader("1. 报告检索、工作区载入与 JSON 导出")
    run_ids = df["run_id"].tolist()
    default_idx = run_ids.index(st.session_state["active_run_id"]) if st.session_state.get("active_run_id") in run_ids else 0
    sel_id = st.selectbox(
        "选择一条历史报告",
        run_ids,
        index=default_idx,
        format_func=lambda rid: (
            lambda r: f"{r['created_utc']} · {r['upload_name']} · {r['predicted_class']} · {r['final_action']} ({rid})"
        )(df[df["run_id"] == rid].iloc[0]),
    )
    sel_rec = store.get_record(sel_id)
    if sel_rec:
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("设为当前活动报告并跳转信号分析", width="stretch"):
            st.session_state.active_run_id = sel_id
            st.session_state.selected_win_idx = 0
            st.session_state.page = "3. 信号分析 (Signal Analysis)"
            st.rerun()
        if b2.button("跳转可信度与智能体页", width="stretch"):
            st.session_state.active_run_id = sel_id
            st.session_state.page = "4. 可信度与智能体 (Trustworthiness & Agent)"
            st.rerun()
        b3.download_button(
            "导出结构化 JSON 报告",
            data=store.export_report_json(sel_id).encode("utf-8"),
            file_name=f"windgear_report_{sel_id}.json",
            mime="application/json",
            width="stretch",
        )
        if sel_rec["frontend_metadata"].get("storage_policy") == STORAGE_RETAIN_LOCAL:
            if b4.button("清理该记录留存原始文件", width="stretch"):
                store.delete_retained_signal(sel_id)
                st.success("已清理本地留存信号文件并保留结构化报告。")
                st.rerun()
        else:
            b4.caption(f"文件保留策略：`{sel_rec['frontend_metadata'].get('storage_policy')}`")

        with st.expander("查看完整报告结构 (backend_report + frontend_metadata + human_review)"):
            st.json(sel_rec)

    # Historical uncertainty & decision trend
    if len(df) >= 2:
        st.subheader("2. 历史不确定性与风险趋势")
        st.plotly_chart(fig_history_trends(df), width="stretch")

        st.subheader("3. 多次诊断运行对比 (Run Comparison)")
        cmp_ids = st.multiselect("选择 2 条以上运行进行对比", run_ids, default=run_ids[: min(3, len(run_ids))])
        if len(cmp_ids) >= 2:
            sub = df[df["run_id"].isin(cmp_ids)]
            cmp_view = pd.DataFrame({
                "报告ID": sub["run_id"],
                "文件名": sub["upload_name"],
                "转速(Hz)": sub["rotational_speed_hz"].map(lambda x: round(float(x), 1)),
                "诊断故障": sub["predicted_class"],
                "最终决策": sub["final_action"],
                "重评估": sub["reassessment_executed"].map(lambda x: "是" if bool(x) else "否"),
                "熵H_r": sub["record_entropy"].map(lambda x: round(float(x), 4)),
                "互信息U_epi": sub["record_epistemic_mi"].map(lambda x: round(float(x), 5)),
                "SNR_q10": sub["window_snr_z_q10"].map(lambda x: round(float(x), 3)),
                "代价q90": sub["expected_cost_q90"].map(lambda x: round(float(x), 4)),
                "耗时(s)": sub["processing_total_sec"].map(lambda x: round(float(x), 2)),
            })
            st.dataframe(cmp_view, hide_index=True, width="stretch")
            fig_cmp = go.Figure()
            for rid in cmp_ids:
                r = store.get_record(rid)
                if not r:
                    continue
                probs = r["backend_report"]["record_probabilities"]
                fig_cmp.add_trace(
                    go.Bar(
                        x=list(CLASSES),
                        y=[probs[c] for c in CLASSES],
                        name=f"{r['frontend_metadata']['upload_name']} ({rid[:6]})",
                    )
                )
            fig_cmp.update_layout(
                barmode="group",
                height=320,
                title="所选历史运行五类概率分布对比",
                yaxis=dict(range=[0, 1.05], title="概率"),
                margin=dict(l=25, r=20, t=42, b=25),
            )
            st.plotly_chart(fig_cmp, width="stretch")

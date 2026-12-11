"""Page 4: Trustworthiness & Agent — uncertainty semantics, policy rules, reassessment, human review."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from workstation import ACTION_COLORS, CLASS_LABELS_ZH, CLASSES
from workstation.charts import fig_class_probabilities
from workstation.report_store import ReportStore

RULE_DESCRIPTIONS = {
    "R0_LOW_RISK_CONSISTENT_ACCEPT": "初始尾部预期风险低、边界信噪比充足且波形与物理分支一致 → 直接自动接受 (ACCEPT)。",
    "R1_UNRESOLVABLE_SEVERE_RISK_AND_ENTROPY": "尾部预期代价 R_acc_q90 > 2.50 且记录熵 H_r > 0.85，属于重评估难以消解的高风险记录 → 直接升级人工复核 (HUMAN_REVIEW)。",
    "R2A_RISK_Q90_EXCEEDS_C_REVIEW": "尾部预期错判代价 R_acc_q90 超过人工复核基准成本 C_REVIEW (1.5) → 触发 16 转物理重评估 (REASSESS)。",
    "R2B_LOW_MARGIN_SNR_Q10": "窗口 10% 分位边界信噪比 SNR_z_q10 < 1.50 且 R_acc_q90 > 0.35 → 触发 16 转物理重评估 (REASSESS)。",
    "R2C_BRANCH_DISAGREEMENT": "波形与物理分层后验分歧 (D_JS > 0.20 或 |ΔG1| > 0.25) → 触发 16 转物理重评估 (REASSESS)。",
    "R2D_HIGH_RECORD_ENTROPY": "记录级预测熵 H_r > 0.45 → 触发 16 转物理重评估 (REASSESS)。",
    "G1_BLOCK_ACCEPT_G2_WAVEFORM_CONFLICT": "重评估防误放行护栏 G1：预测为 G1 齿故障，但全波形 W5 倾向非齿组 → 禁止自动放行，转人工复核。",
    "G2_BLOCK_ACCEPT_POST_REASSESS_DISAGREEMENT": "重评估护栏 G2：16 转后跨分支分歧或风险仍超限 → 转人工复核 (HUMAN_REVIEW)。",
    "R3_REASSESS_RESOLVED_TO_ACCEPT": "16 转物理重评估后概率收敛且全部安全护栏通过 → 最终决策 ACCEPT。",
}


def _recommended_next_action(action: str, high_speed: bool) -> str:
    if action == "ACCEPT":
        if high_speed:
            return "尽管后端返回 ACCEPT，因输入转速处于 >35 Hz 实验性工况区间，仍需工程人员二次抽检并记录工况条件。"
        return "可自动归档并接受当前五分类诊断结果；建议同步留存关键高熵窗口证据以备周期复查。"
    if action == "REASSESS":
        return "需执行 16 转物理重评估（若离线接口返回 REASSESS 状态，请补充长窗振动数据后重新运行）。"
    return "高风险/分支冲突未消解：请立即安排故障诊断工程师结合第 3 页原始波形与 FFT/包络谱完成人工复核与标注。"


def render(store: ReportStore) -> None:
    st.title("可信度与智能体决策 (Trustworthiness & Agent)")
    st.caption("严格读取后端 Policy v2 决策输出与分支不确定性证据，不在前端重算阈值或篡改决策")

    df_hist = store.list_records(limit=100)
    active_id = st.session_state.get("active_run_id")
    if not active_id and not df_hist.empty:
        active_id = str(df_hist.iloc[0]["run_id"])
        st.session_state.active_run_id = active_id

    if not active_id:
        st.info("暂无可审查的诊断记录。请先在“2. 在线诊断”执行一次真实推理。")
        return

    if not df_hist.empty:
        opts = df_hist["run_id"].tolist()
        if active_id in opts:
            chosen_id = st.selectbox(
                "选择诊断记录",
                opts,
                index=opts.index(active_id),
                format_func=lambda rid: (
                    lambda r: f"{r['upload_name']} · {r['predicted_class']} · {r['final_action']} ({rid})"
                )(df_hist[df_hist["run_id"] == rid].iloc[0]),
            )
            if chosen_id != active_id:
                st.session_state.active_run_id = chosen_id
                active_id = chosen_id

    record = store.get_record(active_id)
    if not record:
        st.error("未能读取选定记录。")
        return

    rep = record["backend_report"]
    action = rep["agent_action"]
    pred = rep["predicted_class"]
    pu = rep["predictive_uncertainty"]
    pau = rep["parameter_uncertainty"]
    bd = rep["branch_disagreement"]
    rk = rep["record_risk"]
    de = rep["decision_evidence"]
    bc = rep.get("branch_comparison", {})
    sq = rep.get("signal_quality", {})
    inp = rep["input_metadata"]
    high_speed = float(inp.get("rotational_speed_hz", 0.0)) > 35.0

    # 1. Decision Header
    act_color = ACTION_COLORS.get(action, "#334155")
    c_top1, c_top2 = st.columns([1.1, 1.5])
    with c_top1:
        st.markdown(
            f"<div style='padding:14px 16px;border-radius:10px;background:{act_color}14;border:1.5px solid {act_color};'>"
            f"<div style='font-size:12px;color:#475569;'>后端最终决策 (Backend Policy v2)</div>"
            f"<div style='font-size:26px;font-weight:700;color:{act_color};'>{action}</div>"
            f"<div style='margin-top:6px;'>最终诊断：<b>{CLASS_LABELS_ZH.get(pred, pred)}</b> · 初始策略：<code>{de.get('selected_action')}</code></div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c_top2:
        st.markdown("**工程下一步建议**")
        if action == "HUMAN_REVIEW":
            st.error(_recommended_next_action(action, high_speed))
        elif high_speed or action == "REASSESS":
            st.warning(_recommended_next_action(action, high_speed))
        else:
            st.success(_recommended_next_action(action, high_speed))

    # 2. Calibrated Probabilities & Branch Physics Nodes
    st.subheader("1. 校准五类概率与物理/波形分支分解")
    st.plotly_chart(fig_class_probabilities(rep["record_probabilities"], w5_probs=bc.get("w5_record_probabilities")), width="stretch")

    if bc:
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("物理粗分组 P(G1 齿故障)", f"{bc.get('physics_node_g1_coarse_prob', 0.0):.4f}")
        n2.metric("物理缺齿节点 P(M | G1)", f"{bc.get('physics_node_missing_given_g1_prob', 0.0):.4f}")
        n3.metric("物理磨损节点 P(W | {B,W})", f"{bc.get('physics_node_wear_given_wb_prob', 0.0):.4f}")
        n4.metric("波形 G2 裂纹 P(R | G2)", f"{bc.get('g2_waveform_root_crack_given_g2_prob', 0.0):.4f}")

    # 3. Strict Semantic Separation of Uncertainty & Disagreement
    st.subheader("2. 不确定性、分支分歧、漂移参考与信号质量")
    u1, u2, u3, u4, u5 = st.columns(5)
    u1.metric("预测熵 H_r", f"{pu['record_entropy_H_r']:.5f}", f"窗均值 {pu['window_entropy_mean']:.4f}")
    u2.metric("认知互信息 U_epi_r", f"{pau['record_epistemic_mi_U_epi_r']:.6f}", f"M={pau['mc_and_param_draws_M']}")
    u3.metric("偶然不确定性", "null (不可辨识)", "单标签交叉熵未捏造")
    u4.metric("边界 SNR_z (q10)", f"{pau['window_snr_z_q10']:.4f}", "主导错误排序特征")
    u5.metric("尾部期望代价 R_acc_q90", f"{rk['epistemic_q90_cost_R_acc_q90']:.4f}", f"均值 {rk['expected_cost_R_acc']:.4f}")

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("分支 JS 分歧 (d_js_mean)", f"{bd['d_js_mean']:.5f}")
    b2.metric("粗分组差 |ΔG1|", f"{bd['delta_g1_mean']:.5f}")
    b3.metric("物理马氏距离 q90 (仅参考)", f"{bd.get('d_phys_mahalanobis_q90_info', '—')}")
    b4.metric("波形马氏距离 q90 (仅参考)", f"{bd.get('d_wave_mahalanobis_q90_info', '—')}")
    st.caption(
        f"参数后验类型：`{pau.get('calibrated_posterior_type')}`；"
        f"原始特征漂移距离不直接触发拒识（`raw_shift_gating=False`），"
        f"信号质量检查：NaN/Inf={sq.get('nan_inf_count', 0)}, 零方差={sq.get('zero_variance_flag', False)}。"
    )

    # 4. Structured 4-Part Causal Decision Explanation & Before/After Reassessment Table
    st.subheader("3. 可信度归因四维解析与 Policy v2 决策追溯")
    top_prob = float(rep["record_probabilities"].get(pred, 0.0))
    init_u = de.get("initial_uncertainty") or {}
    init_r = de.get("initial_risk") or {}
    re_res = de.get("reassessment_result") or {}
    re_exec = bool(de.get("reassessment_executed"))

    causal_rows = [
        {
            "核心问题": "① 为什么判定该类别？",
            "关键定量指标": f"P({pred})={top_prob:.4f}, P(G1)={bc.get('physics_node_g1_coarse_prob', 0.0):.3f}, P(W|BW)={bc.get('physics_node_wear_given_wb_prob', 0.0):.3f}",
            "工程物理解释": "分级贝叶斯融合先以物理分支判别齿故障粗分组 G1 与磨损/断齿条件概率，再结合波形分支判别正常/齿根裂纹 G2。",
        },
        {
            "核心问题": "② 当前结果有多可靠？",
            "关键定量指标": f"H_r={pu['record_entropy_H_r']:.4f}, U_epi_r={pau['record_epistemic_mi_U_epi_r']:.5f}, aleatoric=null, SNR_z_q10={pau['window_snr_z_q10']:.3f}",
            "工程物理解释": "H_r 衡量总预测不确定性；U_epi_r 来自 MC Dropout 与参数后验方差（认知不确定性）；SNR_z 越低代表物理/波形判决边界越弱。",
        },
        {
            "核心问题": "③ 支持证据来自哪里？",
            "关键定量指标": f"D_JS={bd['d_js_mean']:.4f}, |ΔG1|={bd['delta_g1_mean']:.4f}, 规则={', '.join(de.get('triggered_rules', []))}",
            "工程物理解释": "物理与波形分支一致性、信号质量硬检 (NaN/零方差) 及 8转/16转物理重评估工具输出共同构成可追溯证据链。",
        },
        {
            "核心问题": f"④ 为什么做出 {action} 决策？",
            "关键定量指标": f"R_acc_q90={rk['epistemic_q90_cost_R_acc_q90']:.4f} vs 审核阈值 C_REVIEW={rk['cost_review_threshold']}",
            "工程物理解释": _recommended_next_action(action, high_speed),
        },
    ]
    st.dataframe(pd.DataFrame(causal_rows), hide_index=True, width="stretch")

    st.markdown("**触发规则链与说明**")
    rule_rows = [
        {"规则编号": rcode, "规则判定说明": RULE_DESCRIPTIONS.get(rcode, "后端策略触发规则")}
        for rcode in de.get("triggered_rules", [])
    ]
    st.dataframe(pd.DataFrame(rule_rows), hide_index=True, width="stretch")

    st.markdown("**8 转初始状态 vs 16 转物理重评估对比**")
    init_pred = str(de.get("initial_prediction", pred))
    init_hr = init_u.get("H_r", init_u.get("record_entropy_H_r"))
    init_uepi = init_u.get("U_epi_r", init_u.get("record_epistemic_mi_U_epi_r"))
    init_rq90 = init_r.get("R_acc_q90", init_r.get("epistemic_q90_cost_R_acc_q90"))

    cmp_rows = [
        {
            "阶段": "初始 8 转推理",
            "动作决策": str(de.get("selected_action")),
            "诊断故障": CLASS_LABELS_ZH.get(init_pred, init_pred),
            "预测熵 H_r": f"{float(init_hr):.5f}" if init_hr is not None else "—",
            "认知互信息 U_epi_r": f"{float(init_uepi):.6f}" if init_uepi is not None else "—",
            "尾部代价 R_acc_q90": f"{float(init_rq90):.4f}" if init_rq90 is not None else "—",
        },
        {
            "阶段": f"最终输出 ({'已执行 16 转重评估' if re_exec else '未触发重评估'})",
            "动作决策": action,
            "诊断故障": f"{CLASS_LABELS_ZH.get(pred, pred)} ({top_prob:.1%})",
            "预测熵 H_r": f"{pu['record_entropy_H_r']:.5f}",
            "认知互信息 U_epi_r": f"{pau['record_epistemic_mi_U_epi_r']:.6f}",
            "尾部代价 R_acc_q90": f"{rk['epistemic_q90_cost_R_acc_q90']:.4f}",
        },
    ]
    st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")

    with st.expander("查看原始后端决策证据 JSON (initial_uncertainty / initial_risk / reassessment_result)", expanded=False):
        c_j1, c_j2 = st.columns(2)
        with c_j1:
            st.markdown("**initial_uncertainty / initial_risk**")
            st.json({"initial_uncertainty": init_u, "initial_risk": init_r})
        with c_j2:
            st.markdown(f"**reassessment_tool = {de.get('reassessment_tool')}**")
            st.json(re_res if re_exec else {"reassessment_executed": False})

    if rep.get("warnings"):
        st.warning("后端告警标签：" + " · ".join(str(w) for w in rep["warnings"]))

    # 5. Human Review Annotation (Persisted separately from unmodified backend_report)
    st.subheader("4. 工程师人工复核标注（持久化存储，不覆盖模型原预测）")
    hr = record.get("human_review", {})
    if hr.get("status") == "REVIEWED":
        st.info(f"当前已复核（{hr.get('reviewed_utc')}）：标注结果 = **{hr.get('label')}** · 备注：{hr.get('note')}")

    label_choices = ["维持模型结论 (未修改)"] + list(CLASSES) + ["需进一步拆机排查"]
    curr_idx = label_choices.index(hr["label"]) if hr.get("label") in label_choices else 0
    with st.form(key=f"human_review_form_{record['run_id']}"):
        rev_label = st.selectbox("复核判定类别", label_choices, index=curr_idx)
        rev_note = st.text_area("工程师复核依据 / 现场说明", value=hr.get("note", ""))
        submitted = st.form_submit_button("保存人工复核记录", type="primary")
    if submitted:
        store.save_human_review(record["run_id"], rev_label, rev_note)
        st.success("人工复核标注已写入 SQLite 历史库，后端原始 InferenceReport 保持只读不变。")
        st.rerun()

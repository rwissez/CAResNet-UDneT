"""Page 3: Signal Analysis — linked window inspection, raw waveform, FFT/PSD, heatmap, uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from workstation import CLASS_LABELS_ZH, CLASSES
from workstation.backend_service import get_signal_for_record
from workstation.charts import (
    compute_fft_and_psd,
    compute_time_domain_metrics,
    extract_window_slice,
    fig_signal_quality,
    fig_uncertainty_traces,
    fig_waveform_overview,
    fig_window_heatmap,
    fig_window_spectrum,
    fig_window_waveform,
)
from workstation.report_store import ReportStore


def _set_window_idx(slider_key: str, target_idx: int) -> None:
    """Callback executed before rerun so Streamlit slider and state stay synchronized."""
    st.session_state[slider_key] = int(target_idx)
    st.session_state.selected_win_idx = int(target_idx)


def render(store: ReportStore) -> None:
    st.title("信号分析 (Signal Analysis)")
    st.caption("严格基于后端真实切窗起点 window_starts[i] 与 window_length=4096 的时域、频域、概率与不确定性联动检视")

    active_id = st.session_state.get("active_run_id")
    df_hist = store.list_records(limit=100)
    if not active_id and not df_hist.empty:
        active_id = str(df_hist.iloc[0]["run_id"])
        st.session_state.active_run_id = active_id

    if not active_id:
        st.info("暂无可分析的诊断记录。请先前往“2. 在线诊断”运行一次推理。")
        return

    if not df_hist.empty:
        opts = df_hist["run_id"].tolist()
        if active_id in opts:
            chosen_id = st.selectbox(
                "选择要检视的诊断记录",
                opts,
                index=opts.index(active_id),
                format_func=lambda rid: (
                    lambda r: f"{r['upload_name']} · {r['predicted_class']} · {r['final_action']} ({rid})"
                )(df_hist[df_hist["run_id"] == rid].iloc[0]),
            )
            if chosen_id != active_id:
                st.session_state.active_run_id = chosen_id
                st.session_state.selected_win_idx = 0
                active_id = chosen_id

    record = store.get_record(active_id)
    if not record:
        st.error("未能读取选定诊断报告。")
        return

    rep = record["backend_report"]
    wp = rep["window_predictions"]
    pu = rep["predictive_uncertainty"]
    pau = rep["parameter_uncertainty"]
    inp = rep["input_metadata"]
    fs = int(inp["sample_rate_hz"])
    speed_hz = float(inp["rotational_speed_hz"])
    win_len = int(wp["window_length"])
    win_starts = wp["window_starts"]
    probs_matrix = np.asarray(wp["probs"], dtype=np.float64)
    n_win = len(probs_matrix)
    ent_series = pu.get("window_entropy_series", [])
    mi_series = pau.get("window_epistemic_mi_series", [])
    snr_series = pau.get("window_snr_z_series", [])

    slider_key = f"win_slider_{active_id}"
    max_idx = max(0, n_win - 1)
    if slider_key not in st.session_state:
        init_idx = int(st.session_state.get("selected_win_idx", 0))
        st.session_state[slider_key] = min(max(0, init_idx), max_idx)
    elif int(st.session_state[slider_key]) > max_idx:
        st.session_state[slider_key] = max_idx

    # 1. Visual Centerpiece: Linked Window Selector, Waveform Segment & Spectrum
    st.subheader("1. 联动窗口定位与时域 / 频域信号分析（核心工作区）")
    b1, b2, b3, b4 = st.columns([1, 1, 1, 1.4])
    if ent_series:
        b1.button(
            "跳转最大预测熵窗口",
            width="stretch",
            on_click=_set_window_idx,
            args=(slider_key, int(np.argmax(ent_series))),
        )
    if mi_series:
        b2.button(
            "跳转最大认知互信息窗口",
            width="stretch",
            on_click=_set_window_idx,
            args=(slider_key, int(np.argmax(mi_series))),
        )
    if snr_series:
        b3.button(
            "跳转最小边际 SNR_z 窗口",
            width="stretch",
            on_click=_set_window_idx,
            args=(slider_key, int(np.argmin(snr_series))),
        )

    idx = int(
        st.slider(
            f"当前检视窗口索引 (0 .. {max_idx})",
            min_value=0,
            max_value=max_idx,
            key=slider_key,
        )
    )
    st.session_state.selected_win_idx = idx
    win_start = int(win_starts[idx])

    with b4:
        st.metric(
            "选中窗口物理位置",
            f"#{idx} @ {win_start / fs:.3f} s",
            f"样本 {win_start:,}–{win_start + win_len:,}",
        )

    p_win = probs_matrix[idx]
    win_pred_cls = CLASSES[int(np.argmax(p_win))]
    st.markdown(f"**窗口 #{idx} 联动详情**（后端预测：`{CLASS_LABELS_ZH[win_pred_cls]}`）")
    wcols = st.columns(5)
    for k, cls in enumerate(CLASSES):
        wcols[k].metric(CLASS_LABELS_ZH[cls].split(" ")[0], f"{p_win[k]:.4f}")

    u_cols = st.columns(3)
    if idx < len(ent_series):
        u_cols[0].metric("该窗预测熵 H", f"{ent_series[idx]:.5f}")
    if idx < len(mi_series):
        u_cols[1].metric("该窗认知互信息 U_epi", f"{mi_series[idx]:.6f}")
    if idx < len(snr_series):
        u_cols[2].metric("该窗边际 SNR_z", f"{snr_series[idx]:.4f}")

    raw_2ch = get_signal_for_record(record)
    if raw_2ch is not None:
        seg_2ch, real_start, real_end = extract_window_slice(raw_2ch, win_start, win_len)
        st.plotly_chart(fig_waveform_overview(raw_2ch, fs, real_start, real_end - real_start), width="stretch")

        spec_ch = st.radio("频谱分析通道", [0, 1], format_func=lambda c: f"CH{c}", horizontal=True)
        c_wave, c_td = st.columns([1.45, 1.0])
        with c_wave:
            st.plotly_chart(fig_window_waveform(seg_2ch, real_start, fs), width="stretch")
        with c_td:
            st.markdown("**全记录 vs 所选窗口时域统计**")
            td_win = compute_time_domain_metrics(raw_2ch, start=real_start, end=real_end).assign(范围="所选窗口")
            td_all = compute_time_domain_metrics(raw_2ch, start=0, end=len(raw_2ch)).assign(范围="整条记录")
            st.dataframe(pd.concat([td_win, td_all], ignore_index=True), hide_index=True, width="stretch")

        spec = compute_fft_and_psd(seg_2ch[:, spec_ch], fs=fs)
        fig_sp, fig_env = fig_window_spectrum(spec, speed_hz=speed_hz, fs=fs)
        c_sp1, c_sp2 = st.columns(2) if fig_env is not None else (st.container(), None)
        with c_sp1:
            st.plotly_chart(fig_sp, width="stretch")
        if fig_env is not None and c_sp2 is not None:
            with c_sp2:
                st.plotly_chart(fig_env, width="stretch")
    else:
        st.warning(
            "当前历史记录仅保留了结构化诊断报告（未保留原始振动文件，或已超出本会话 2 条缓存上限）。"
            "如需检视原始波形与 FFT 频谱，请在“在线诊断”页以 `retain_local` 策略重新加载该记录。"
        )

    # 2. Heatmap + Uncertainty trace across all windows
    st.subheader("2. 全局窗口概率热力图与不确定性轨迹")
    st.plotly_chart(fig_window_heatmap(probs_matrix, win_starts, fs, idx), width="stretch")
    st.plotly_chart(fig_uncertainty_traces(ent_series, mi_series, snr_series, idx), width="stretch")

    # 3. Signal-quality summary & channel metrics
    sig_qual = rep.get("signal_quality")
    if sig_qual:
        with st.expander("3. 信号质量指标与通道统计 (Backend Signal Quality)", expanded=False):
            c1, c2 = st.columns([1.2, 1.0])
            with c1:
                st.plotly_chart(fig_signal_quality(sig_qual), width="stretch")
            with c2:
                rows_q = []
                for ch_k, ch_v in sig_qual.get("channels", {}).items():
                    rows_q.append({"通道": ch_k.upper(), **ch_v})
                st.dataframe(pd.DataFrame(rows_q), hide_index=True, width="stretch")
                st.caption(
                    f"样本数 {sig_qual['n_samples']:,} · 采样率 {sig_qual['sample_rate_hz']} Hz · "
                    f"NaN/Inf={sig_qual['nan_inf_count']} · 零方差={sig_qual['zero_variance_flag']}"
                )

"""Modular Plotly engineering charts and signal/spectral helpers for WindGear Workstation."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import hilbert, welch

from workstation import ACTION_COLORS, CLASS_COLORS, CLASS_LABELS_ZH, CLASSES


def compute_time_domain_metrics(raw_2ch: np.ndarray, start: int = 0, end: int | None = None) -> pd.DataFrame:
    """Compute engineering time-domain metrics on full signal or selected window."""
    seg = np.asarray(raw_2ch[start:end], dtype=np.float64)
    rows = []
    for ch in range(seg.shape[1]):
        x = seg[:, ch]
        rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        std = float(np.std(x)) if len(x) else 0.0
        crest = float(peak / max(rms, 1e-12))
        kurt = float(np.mean((x - np.mean(x)) ** 4) / max(std ** 4, 1e-12)) if len(x) else 0.0
        near_peak = float(np.mean(np.abs(x) >= 0.999 * max(peak, 1e-12))) if peak > 0 else 1.0
        rows.append({
            "通道": f"CH{ch}",
            "RMS": round(rms, 5),
            "峰值 (Peak)": round(peak, 5),
            "标准差 (Std)": round(std, 5),
            "峭度 (Kurtosis)": round(kurt, 4),
            "峰值因子 (Crest)": round(crest, 4),
            "削波比例 (Near-Peak)": round(near_peak, 6),
        })
    return pd.DataFrame(rows)


def extract_window_slice(raw_2ch: np.ndarray, win_start: int, win_len: int) -> tuple[np.ndarray, int, int]:
    """Slice exact backend window [win_start : win_start + win_len] cleanly bounded to signal length."""
    start = max(0, int(win_start))
    end = min(len(raw_2ch), start + int(win_len))
    return raw_2ch[start:end], start, end


def compute_fft_and_psd(seg_1d: np.ndarray, fs: int) -> dict[str, np.ndarray]:
    """Compute Hanning-windowed FFT magnitude and Welch PSD for a 1D segment."""
    x = np.asarray(seg_1d, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if n < 16:
        raise ValueError(f"Segment too short for spectral analysis: {n}")
    win = np.hanning(n)
    norm_factor = max(float(np.sum(win)) / 2.0, 1e-12)
    freqs_fft = np.fft.rfftfreq(n, d=1.0 / float(fs))
    amp_fft = np.abs(np.fft.rfft(x * win)) / norm_factor

    nperseg = min(1024, n)
    freqs_psd, psd = welch(x, fs=float(fs), nperseg=nperseg)

    env = np.abs(hilbert(x))
    env = env - np.mean(env)
    amp_env = np.abs(np.fft.rfft(env * win)) / norm_factor
    return {
        "freqs_fft": freqs_fft,
        "amp_fft": amp_fft,
        "freqs_psd": freqs_psd,
        "psd": psd,
        "amp_env": amp_env,
    }


def fig_class_probabilities(record_probs: dict[str, float], w5_probs: dict[str, float] | None = None) -> go.Figure:
    fig = go.Figure()
    y_hier = [float(record_probs.get(c, 0.0)) for c in CLASSES]
    labels = [CLASS_LABELS_ZH[c] for c in CLASSES]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=y_hier,
            name="最终校准分层概率 (P_final)",
            marker_color=[CLASS_COLORS[c] for c in CLASSES],
            text=[f"{v:.3f}" for v in y_hier],
            textposition="outside",
        )
    )
    if w5_probs is not None:
        y_w5 = [float(w5_probs.get(c, 0.0)) for c in CLASSES]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=y_w5,
                name="单波形分支参考 (W5)",
                marker_color="#64748b",
                opacity=0.65,
                text=[f"{v:.3f}" for v in y_w5],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        height=340,
        yaxis=dict(range=[0, 1.12], title="概率"),
        xaxis_title="故障类别",
        margin=dict(l=30, r=20, t=35, b=30),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def fig_window_heatmap(probs_matrix: np.ndarray, window_starts: list[int], fs: int, selected_idx: int) -> go.Figure:
    n_win = len(probs_matrix)
    x_idx = np.arange(n_win)
    t_sec = np.asarray(window_starts, dtype=np.float64) / float(fs)
    custom = np.column_stack([t_sec, np.asarray(window_starts, dtype=np.int64)])
    fig = go.Figure(
        go.Heatmap(
            z=probs_matrix.T,
            x=x_idx,
            y=[CLASS_LABELS_ZH[c] for c in CLASSES],
            colorscale="YlGnBu",
            zmin=0.0,
            zmax=1.0,
            customdata=np.broadcast_to(custom[None, :, :], (5, n_win, 2)),
            hovertemplate="窗 %{x} (%{customdata[0]:.2f}s)<br>类别: %{y}<br>概率: %{z:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=int(selected_idx), line_color="#ea580c", line_width=2, line_dash="dash")
    fig.update_layout(
        title="五类逐窗概率热图（橙色虚线为当前检视窗）",
        xaxis_title="窗口索引",
        yaxis_title="故障类别",
        height=290,
        margin=dict(l=30, r=20, t=42, b=30),
    )
    return fig


def fig_uncertainty_traces(
    entropy_series: list[float],
    mi_series: list[float],
    snr_series: list[float],
    selected_idx: int,
) -> go.Figure:
    x = np.arange(len(entropy_series))
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("逐窗预测熵 H 与认知互信息 U_epi", "逐窗激活路径边际信噪比 SNR_z（越低越接近决策边界）"),
    )
    fig.add_trace(go.Scatter(x=x, y=entropy_series, name="预测熵 H", line=dict(color="#0284c7", width=1.8)), row=1, col=1)
    if len(mi_series) == len(x):
        fig.add_trace(go.Scatter(x=x, y=mi_series, name="认知互信息 U_epi", line=dict(color="#d97706", width=1.8)), row=1, col=1)
    if len(snr_series) == len(x):
        fig.add_trace(go.Scatter(x=x, y=snr_series, name="边际 SNR_z", line=dict(color="#0d9488", width=1.8)), row=2, col=1)
        fig.add_hline(y=1.5, line_dash="dot", line_color="#dc2626", annotation_text="参考阈值 1.5", row=2, col=1)
    fig.add_vline(x=int(selected_idx), line_color="#ea580c", line_width=2, line_dash="dash")
    fig.update_layout(height=410, margin=dict(l=30, r=20, t=45, b=25), legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(title_text="窗口索引", row=2, col=1)
    return fig


def fig_waveform_overview(raw_2ch: np.ndarray, fs: int, win_start: int, win_len: int) -> go.Figure:
    n = len(raw_2ch)
    step = max(1, n // 4000)
    idx = np.arange(0, n, step)
    t = idx / float(fs)
    fig = go.Figure()
    for ch, col in ((0, "#1d4ed8"), (1, "#0f766e")):
        fig.add_trace(go.Scattergl(x=t, y=raw_2ch[idx, ch], mode="lines", name=f"CH{ch}", line=dict(color=col, width=1.1)))
    x0 = float(win_start) / float(fs)
    x1 = float(min(n, win_start + win_len)) / float(fs)
    fig.add_vrect(x0=x0, x1=x1, fillcolor="#f97316", opacity=0.25, line_width=1.5, line_color="#ea580c")
    fig.update_layout(
        title=f"全记录双通道原始波形总览（下采样步长 {step}，橙色高亮为当前所选 4096 点窗口）",
        xaxis_title="时间 / s",
        yaxis_title="振动幅值",
        height=280,
        margin=dict(l=30, r=20, t=42, b=25),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def fig_window_waveform(seg_2ch: np.ndarray, win_start: int, fs: int) -> go.Figure:
    t = (np.arange(len(seg_2ch)) + int(win_start)) / float(fs)
    fig = go.Figure()
    for ch, col in ((0, "#1d4ed8"), (1, "#0f766e")):
        fig.add_trace(go.Scattergl(x=t, y=seg_2ch[:, ch], mode="lines", name=f"CH{ch}", line=dict(color=col, width=1.3)))
    fig.update_layout(
        title=f"所选窗口全分辨率原始波形（起始样本 {win_start:,} · 共 {len(seg_2ch)} 点）",
        xaxis_title="时间 / s",
        yaxis_title="振动幅值",
        height=290,
        margin=dict(l=30, r=20, t=42, b=25),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def fig_window_spectrum(spec: dict[str, np.ndarray], speed_hz: float | None = None, fs: int = 48000) -> tuple[go.Figure, go.Figure | None]:
    fig_sp = make_subplots(rows=1, cols=2, subplot_titles=("FFT 振幅谱 (Hanning)", "Welch 功率谱密度 (PSD)"))
    fig_sp.add_trace(go.Scatter(x=spec["freqs_fft"], y=spec["amp_fft"], name="FFT 振幅", line=dict(color="#1d4ed8", width=1.4)), row=1, col=1)
    fig_sp.add_trace(go.Scatter(x=spec["freqs_psd"], y=spec["psd"], name="Welch PSD", line=dict(color="#0f766e", width=1.4)), row=1, col=2)
    fig_sp.update_xaxes(title_text="频率 / Hz", row=1, col=1)
    fig_sp.update_xaxes(title_text="频率 / Hz", row=1, col=2)
    fig_sp.update_yaxes(title_text="幅值", row=1, col=1)
    fig_sp.update_yaxes(title_text="PSD (log)", type="log", row=1, col=2)
    fig_sp.update_layout(height=300, margin=dict(l=30, r=20, t=42, b=25), showlegend=False)

    fig_env = None
    if speed_hz and float(speed_hz) > 0:
        freqs = spec["freqs_fft"]
        orders = freqs / float(speed_hz)
        mask = orders <= min(25.0, (fs / 2.0) / float(speed_hz))
        fig_env = go.Figure(
            go.Scatter(x=orders[mask], y=spec["amp_env"][mask], mode="lines", name="包络谱", line=dict(color="#9333ea", width=1.5))
        )
        fig_env.add_vline(x=3.125, line_dash="dot", line_color="#dc2626", annotation_text="3.125X (WT Sun Fault)")
        fig_env.update_layout(
            title="当前窗口 Hilbert 包络阶次谱（f / 转速，展示参考）",
            xaxis_title="阶次 (X)",
            yaxis_title="包络幅值",
            height=260,
            margin=dict(l=30, r=20, t=40, b=25),
        )
    return fig_sp, fig_env


def fig_signal_quality(sig_qual: dict[str, Any]) -> go.Figure:
    chs = sig_qual.get("channels", {})
    names = sorted(chs.keys())
    fig = make_subplots(rows=1, cols=2, subplot_titles=("通道 RMS 与峰值对比", "通道峰值因子 (Crest Factor)"))
    fig.add_trace(go.Bar(x=names, y=[chs[c]["rms"] for c in names], name="RMS", marker_color="#1d4ed8"), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=[chs[c]["peak"] for c in names], name="Peak", marker_color="#f59e0b"), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=[chs[c]["crest_factor"] for c in names], name="Crest", marker_color="#0f766e"), row=1, col=2)
    fig.update_layout(height=270, margin=dict(l=30, r=20, t=42, b=25), barmode="group")
    return fig


def fig_fault_distribution(fault_counts: dict[str, int], action_counts: dict[str, int]) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("诊断类别分布", "Agent 最终决策分布"))
    cls_x = [CLASS_LABELS_ZH.get(k, k) for k in CLASSES if fault_counts.get(k, 0) > 0]
    cls_y = [fault_counts.get(k, 0) for k in CLASSES if fault_counts.get(k, 0) > 0]
    cls_c = [CLASS_COLORS[k] for k in CLASSES if fault_counts.get(k, 0) > 0]
    fig.add_trace(go.Bar(x=cls_x, y=cls_y, marker_color=cls_c, text=cls_y, textposition="outside"), row=1, col=1)

    act_keys = [k for k in ("ACCEPT", "REASSESS", "HUMAN_REVIEW") if action_counts.get(k, 0) > 0]
    act_y = [action_counts.get(k, 0) for k in act_keys]
    act_c = [ACTION_COLORS[k] for k in act_keys]
    fig.add_trace(go.Bar(x=act_keys, y=act_y, marker_color=act_c, text=act_y, textposition="outside"), row=1, col=2)
    fig.update_layout(height=300, margin=dict(l=25, r=20, t=42, b=25), showlegend=False)
    return fig


def fig_history_trends(df: pd.DataFrame) -> go.Figure:
    sub = df.sort_values("created_utc").reset_index(drop=True)
    x = [f"{i+1}:{n[:14]}" for i, n in enumerate(sub["upload_name"])]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("历史记录熵 H_r 与认知互信息 U_epi 趋势", "历史记录尾部期望风险 R_acc_q90 趋势"))
    fig.add_trace(go.Scatter(x=x, y=sub["record_entropy"], mode="lines+markers", name="记录熵 H_r", line=dict(color="#0284c7")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=sub["record_epistemic_mi"], mode="lines+markers", name="认知互信息 U_epi", line=dict(color="#d97706")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=sub["expected_cost_q90"], mode="lines+markers", name="R_acc_q90", line=dict(color="#dc2626")), row=2, col=1)
    fig.add_hline(y=1.5, line_dash="dot", line_color="#64748b", annotation_text="C_REVIEW=1.5", row=2, col=1)
    fig.update_layout(height=390, margin=dict(l=30, r=20, t=42, b=25), legend=dict(orientation="h", y=1.08))
    return fig

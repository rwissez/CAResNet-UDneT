"""Operational Streamlit views using only presentation-layer adapters."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from diagnosis_platform import (CLASSES, HERE, M5Adapter, Phase25ReplayAdapter,
                                HierSOIPAdapter, TaskManager, history, read_record)

ZH = dict(zip(CLASSES, ["健康", "断齿", "缺齿", "齿根裂纹", "磨损"]))
ROOT = HERE.parent


@st.cache_resource
def manager() -> TaskManager:
    return TaskManager()


def title(label: str, subtitle: str) -> None:
    st.title(label)
    st.caption(subtitle)


def chart_signal(signal: np.ndarray, fs: float, end: int | None = None) -> None:
    if end is not None:
        signal = signal[:, :max(1, end)]
    step = max(1, signal.shape[1] // 3200)
    t = np.arange(0, signal.shape[1], step) / fs
    fig = go.Figure()
    for c in range(signal.shape[0]):
        fig.add_trace(go.Scattergl(x=t, y=signal[c, ::step], mode="lines", name=f"CH{c}"))
    fig.update_layout(height=280, margin=dict(l=25,r=15,t=20,b=25),
                      xaxis_title="记录时间 / s", yaxis_title="原始振动幅值")
    st.plotly_chart(fig, width='stretch')


def spectrum(signal: np.ndarray, fs: float, speed: float | None) -> None:
    from scipy.signal import hilbert
    x = np.asarray(signal[:min(len(signal), 65536)], dtype=np.float64)
    x = x - x.mean()
    if len(x) < 8:
        return
    window = np.hanning(len(x))
    freq = np.fft.rfftfreq(len(x), 1/fs)
    spec = np.abs(np.fft.rfft(x*window))
    env = np.abs(hilbert(x))
    env_spec = np.abs(np.fft.rfft((env-env.mean())*window))
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.line(x=freq, y=spec, labels={"x":"频率 / Hz", "y":"FFT 幅值"},
                                title="原始波形频谱（显示片段）"), width='stretch')
    with c2:
        st.plotly_chart(px.line(x=freq, y=env_spec,
                                labels={"x":"频率 / Hz", "y":"包络 FFT 幅值"},
                                title="原始波形包络谱（显示片段）"), width='stretch')
    if speed and speed > 0:
        st.caption("阶次轴仅为频率 / 输入转速的可视化换算；M5 不使用该值推理，未提供齿数时不标注故障特征阶次。")
        mask = freq <= min(fs/2, speed*50)
        st.plotly_chart(px.line(x=freq[mask]/speed, y=env_spec[mask],
                                labels={"x":"阶次 (f / 转速)", "y":"包络 FFT 幅值"},
                                title="包络阶次谱（展示用途）"), width='stretch')


def _input_file():
    source = st.radio("信号来源", ["内置真实示例", "上传文件"], horizontal=True)
    if source == "内置真实示例":
        demos = sorted((HERE / "assets/demo_data").glob("*.npy"))
        chosen = st.selectbox("示例记录", demos, format_func=lambda p: p.name)
        return chosen, "bundled_record", chosen.name if chosen else ""
    upload = st.file_uploader("选择 .MAT 或 .npy", type=["mat", "npy"])
    if upload is None:
        return None, "uploaded_file", ""
    if upload.size > 512*1024*1024:
        st.error("文件超过 512 MB；请截取记录或在本地配置更大的上限。")
        return None, "uploaded_file", upload.name
    suffix = Path(upload.name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(upload.getvalue())
        temp = Path(f.name)
    return temp, "uploaded_file", upload.name


def workspace() -> None:
    title("诊断工作台", "在线文件诊断 · 当前真实推理模型：CAResNet-UD M5")
    selected_model = st.selectbox("推理适配器", ["CAResNet-UD M5 · 可用", "HierSOIP · 等待科研导出"])
    if selected_model.startswith("HierSOIP"):
        st.warning("HierSOIP 在线推理尚未通过端到端验证；当前无法启动诊断。可在实时监测页查看 Phase 2.5 历史回放。")
        return
    adapter = M5Adapter()
    if not adapter.available():
        st.error("M5 权重或校准文件缺失。请恢复 showcase/assets/model/ 中的两个文件。")
        return
    st.info("M5 使用单通道振动和封存的温度、熵阈值；输入转速及机组参数仅保存为元数据，不进入本模型。")
    path, source, name = _input_file()
    signal = None
    try:
        if path:
            signal = read_record(path)
    except Exception as exc:
        st.error(f"输入校验失败：{exc}")
        if st.button("记录数据质量告警", key="file_quality_warning"):
            manager().validation_failure(name, str(exc), source)
            st.success("质量告警已保存。")
    finally:
        if path and source == "uploaded_file":
            path.unlink(missing_ok=True)
    if signal is None:
        return
    c1, c2, c3 = st.columns(3)
    fs = c1.number_input("采样率 / Hz（图轴用）", min_value=1.0, value=48000.0, step=100.0)
    channel = c2.selectbox("M5 推理通道", list(range(signal.shape[0])), format_func=lambda i: f"CH{i}")
    speed = c3.number_input("转速 / r/s（可选）", min_value=0.0, value=0.0, step=1.0)
    st.caption("请核对采样率；默认值仅用于显示时间轴，不代表上传文件的真实采样率。")
    try:
        meta = adapter.validate(signal, fs, channel)
    except Exception as exc:
        st.error(f"输入校验失败：{exc}")
        if st.button("记录数据质量告警", key="signal_quality_warning"):
            manager().validation_failure(name, str(exc), source)
            st.success("质量告警已保存。")
        return
    meta["rotational_speed_hz"] = speed if speed > 0 else None
    st.write(f"通道 {meta['channels']} · 采样点 {meta['samples']:,} · 记录时长 {meta['duration_s']:.2f} s · CH{channel} RMS {meta['rms'][channel]:.4g}")
    chart_signal(signal, fs)
    with st.expander("频域与包络证据（可视化，不参与 M5 推理）"):
        spectrum(signal[channel], fs, speed if speed > 0 else None)
    running = False
    active_id = st.session_state.get("active_run_id")
    if active_id:
        active = manager().get(active_id)
        running = bool(active and active["state"] not in {"COMPLETED","FAILED","CANCELLED"})
    if st.button("开始诊断", type="primary", disabled=running):
        st.session_state.active_run_id = manager().start(signal, meta, name, source)
        st.rerun()
    if active_id:
        task_monitor(active_id)


@st.fragment(run_every="1s")
def task_monitor(run_id: str) -> None:
    task = manager().get(run_id)
    if not task:
        st.warning("任务记录不存在")
        return
    st.subheader(f"任务 {run_id[:10]} · {task['state']}")
    st.caption(f"模型 {task['model_id']} · 文件 {task['input_id']} · 采集时间轴与处理耗时分别计量")
    st.progress(float(task.get("progress", 0)))
    st.write(f"已推理 {task.get('processed_windows', 0)} / {task.get('total_windows', '?')} 个窗口")
    if task.get("window_predictions"):
        last = task["window_predictions"][-1]
        st.caption(f"当前推理位置：采样点 {last['sample_start']:,}（约 {last['sample_start']/task['input_metadata']['sample_rate_hz']:.2f} s）；这是处理位置，不是实时采集时刻。")
    if task["state"] not in {"COMPLETED","FAILED","CANCELLED"}:
        if st.button("取消诊断", key=f"cancel_{run_id}"):
            manager().cancel(run_id)
            st.info("已请求取消；当前推理批次结束后生效。")
    if task["state"] == "FAILED":
        st.error(f"诊断失败：{task.get('error')}")
    if task["state"] == "CANCELLED":
        st.warning("诊断已取消；部分窗口结果仅供过程回看。")
    show_result(task)


def show_result(task: dict) -> None:
    windows = task.get("window_predictions", [])
    if windows:
        values = np.asarray([w["probabilities"] for w in windows], dtype=float)
        visible = values[-200:]
        start = len(values) - len(visible)
        st.plotly_chart(px.line(pd.DataFrame(visible, columns=[ZH[c] for c in CLASSES]).assign(
            窗口=np.arange(start, len(values))), x="窗口", y=[ZH[c] for c in CLASSES],
            title="已完成窗口的五类概率（最近 200 窗）"), width='stretch')
        st.plotly_chart(go.Figure(go.Heatmap(z=visible.T, y=[ZH[c] for c in CLASSES],
                                            x=np.arange(start, len(values)), zmin=0, zmax=1)),
                        width='stretch')
        uncertainty = pd.DataFrame({"窗口": np.arange(start, len(values)),
                                    "预测熵": [w["entropy"] for w in windows[-200:]]})
        if all(w.get("epistemic_score") is not None for w in windows[-200:]):
            uncertainty["M5 内部认知不确定性分数"] = [w["epistemic_score"] for w in windows[-200:]]
        st.plotly_chart(px.line(uncertainty, x="窗口", y=list(uncertainty.columns[1:]),
                                title="逐窗不确定性（数值越高表示不确定性越大；不是概率）"),
                        width='stretch')
    if task["state"] != "COMPLETED":
        return
    p = task["record_probabilities"]
    st.success(f"记录级预测：{ZH.get(task['predicted_class'], task['predicted_class'])} · Agent：{task['agent_action']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("记录预测熵", f"{task['predictive_uncertainty']['record_entropy']:.3f}")
    c2.metric("高熵窗口比例", f"{task['predictive_uncertainty']['high_uncertainty_window_ratio']:.1%}")
    c3.metric("处理耗时", f"{task['processing_time']:.2f} s")
    st.plotly_chart(px.bar(x=[ZH[c] for c in CLASSES], y=p,
                            labels={"x":"故障类别", "y":"记录级模型概率"}), width='stretch')
    st.write("决策证据：", "；".join(task["decision_evidence"]))
    st.caption("熵越大代表五类概率越分散；模型概率不保证预测正确。M5 的 epistemic_score 是模型内部输出，不能与 Phase 2.5 E2 互换。")
    st.download_button("导出完整诊断 JSON", json.dumps(task, ensure_ascii=False, indent=2).encode(),
                       file_name=f"diagnosis_{task['run_id']}.json", mime="application/json",
                       key=f"export_{task['run_id']}")


def monitoring() -> None:
    title("实时监测", "当前无硬件传感器连接；此页提供明确标记的历史记录回放。")
    st.warning("未接入实时采集设备。以下是历史实验回放，不是实时传感器测量。")
    replay = Phase25ReplayAdapter()
    if not replay.available():
        st.info("Phase 2.5 回放产物未提供")
        return
    data = pd.read_csv(ROOT / "phase2_5_hier_soip/outputs/e3_record_aggregation.csv")
    data = data[data.agg_method == "tail_risk_aware"]
    split = st.selectbox("历史划分", sorted(data.split.unique()))
    rows = data[data.split == split]
    file = st.selectbox("历史原始记录", sorted(rows.file.unique()))
    row = rows[rows.file == file].iloc[0]
    st.write(f"历史预测：{ZH.get(row.pred_name, row.pred_name)} · 历史真实标签：{ZH.get(row.true_name, row.true_name)} · 记录熵 {row.H_r:.3f}")
    st.caption("记录级预测来自 Phase 2.5 E3 保存产物；该 CSV 不含逐窗五类概率，也不含逐记录最终 Agent 动作。")
    candidates = list((ROOT / "data/wt_split").rglob(file))
    if not candidates:
        st.info("本机缺少对应原始波形；可查看保存的记录级结果。")
        return
    signal = read_record(candidates[0])
    fs = st.number_input("历史波形采样率 / Hz（核对后填写）", min_value=1.0, value=48000.0, key="replay_fs")
    if "replay_pos" not in st.session_state or st.session_state.get("replay_file") != file:
        st.session_state.replay_pos = 0
        st.session_state.replay_seek = 0
        st.session_state.replay_playing = False
        st.session_state.replay_file = file
    speed = st.select_slider("回放速度", options=[0.5, 1.0, 2.0, 4.0], value=1.0)
    if st.session_state.get("replay_playing"):
        st.session_state.replay_pos = min(100, st.session_state.replay_pos + int(max(1, speed*2)))
        st.session_state.replay_seek = st.session_state.replay_pos
        if st.session_state.replay_pos == 100:
            st.session_state.replay_playing = False
    position = st.slider("定位 / %", 0, 100, key="replay_seek")
    st.session_state.replay_pos = position
    a,b,c = st.columns(3)
    if a.button("播放"):
        st.session_state.replay_playing = True
    if b.button("暂停"):
        st.session_state.replay_playing = False
    if c.button("回到开始"):
        st.session_state.replay_pos = 0
        st.session_state.replay_playing = False
        st.session_state.replay_file = None
        st.rerun()
    end = max(1, int(signal.shape[1]*st.session_state.replay_pos/100))
    chart_signal(signal, fs, end)
    st.caption(f"历史记录时间 {end/fs:.2f}/{signal.shape[1]/fs:.2f} s；回放速度 {speed}×。记录级结果为整条记录的保存结果，非当前回放位置的逐窗预测。")
    if st.session_state.get("replay_playing"):
        import time
        time.sleep(0.35)
        st.rerun()


def agent() -> None:
    title("智能诊断 Agent", "决策来自实际 M5 输出；当前没有可执行的 REASSESS 分析后端。")
    runs = [r for r in history() if r.get("state") == "COMPLETED"]
    if not runs:
        st.info("先在诊断工作台完成一条记录。")
        return
    run = st.selectbox("选择诊断任务", runs, format_func=lambda r: f"{r['created_at']} · {r['input_id']} · {r['run_id'][:8]}")
    st.write(f"**模型动作：{run['agent_action']}** · 预测：{ZH.get(run['predicted_class'], run['predicted_class'])}")
    st.write("证据：", "；".join(run["decision_evidence"]))
    st.caption("ACCEPT 表示符合 M5 已保存的熵规则，不能证明故障真实存在。")
    if st.button("请求重新评估", key=f"reassess_{run['run_id']}"):
        st.warning("REASSESS 当前不可执行：尚无验证通过的附加分析后端；未产生新的模型结论。")
    st.subheader("人工复核")
    with st.form(f"review_{run['run_id']}"):
        label = st.selectbox("人工标注", ["未判定"] + [ZH[c] for c in CLASSES])
        note = st.text_area("复核依据 / 备注")
        submitted = st.form_submit_button("保存人工复核")
    if submitted:
        manager().annotate(run["run_id"], {"label": label, "note": note})
        st.success("人工标注已保存，未覆盖模型预测。")
    if run.get("review"):
        st.json(run["review"])


def warnings() -> None:
    title("告警中心", "仅展示真实诊断运行触发的规则及其证据。")
    entries = [(r, i, w) for r in history() for i, w in enumerate(r.get("warnings", []))]
    if not entries:
        st.info("目前没有诊断告警。")
        return
    category = st.selectbox("类别", ["全部", "EQUIPMENT_FAULT", "DIAGNOSTIC_RELIABILITY", "DATA_QUALITY"])
    status = st.selectbox("状态", ["全部", "OPEN", "ACKNOWLEDGED"])
    for run, idx, warn in entries:
        if category != "全部" and warn["category"] != category: continue
        if status != "全部" and warn["status"] != status: continue
        with st.expander(f"{warn['severity']} · {warn['category']} · {run['input_id']} · {warn['timestamp']}"):
            st.write(warn["evidence"])
            st.write("建议：", warn["recommended_action"])
            st.caption(f"模型 {run['model_id']} / {warn['model_version']} · 状态 {warn['status']}")
            if warn["status"] == "OPEN" and st.button("确认已知悉", key=f"ack_{run['run_id']}_{idx}"):
                manager().acknowledge(run["run_id"], idx)
                st.rerun()


def diagnostic_history() -> None:
    title("诊断历史", "本地 JSON 存档；模型预测与人工标注分别保存。")
    runs = history()
    if not runs:
        st.info("尚无任务记录。")
        return
    st.dataframe(pd.DataFrame([{"时间": r["created_at"], "记录": r["input_id"],
                                "模型": r["model_id"], "状态": r["state"],
                                "预测": ZH.get(r.get("predicted_class"), "—"),
                                "动作": r.get("agent_action") or "—", "run_id": r["run_id"]}
                               for r in runs]), width='stretch', hide_index=True)
    run = st.selectbox("查看详情", runs, format_func=lambda r: f"{r['created_at']} · {r['input_id']}")
    show_result(run)


def system() -> None:
    title("模型与系统管理", "适配器状态、输入约定和研究后端接入状态。")
    for adapter in [M5Adapter(), Phase25ReplayAdapter(), HierSOIPAdapter()]:
        with st.expander(f"{adapter.model_id} · {'可用' if adapter.available() else '未就绪'}"):
            st.json(adapter.schema())
    st.caption("运行记录保存在 showcase/runtime/runs；Phase 2.5 的历史产物保持只读。")


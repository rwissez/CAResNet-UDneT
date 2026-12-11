"""Research diagnosis UI. All predictions and decisions come from the final adapter."""
import json
import tempfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import welch
from phase3_unified_diagnosis.inference_pkg.preprocessing import load_raw_signal_and_metadata

from diagnosis_platform import CLASSES, HERE, RUNS, utc_now, serial
from FINAL_RESEARCH_STAGE.windgear_backend_adapter import WindGearBackendAdapter

BUNDLE = HERE.parent / 'phase4_targeted_repair' / 'model_bundle_v2'


@st.cache_resource
def backend():
    return WindGearBackendAdapter(bundle_dir=BUNDLE, device='auto')


def workspace():
    st.title('齿轮箱诊断工作台')
    st.caption('文件上传 → 原始信号检视 → 实际模型推理 → 风险决策')
    upload = st.file_uploader('上传振动记录', type=['mat', 'npy'])
    if upload is None:
        return
    speed = st.number_input('转速 / Hz（必填）', min_value=0.0, value=0.0)
    rate = st.number_input('采样率 / Hz（MAT 可从文件读取；NPY 必填）', min_value=0, value=0)
    channel_a = st.number_input('第一振动通道', min_value=0, value=0)
    channel_b = st.number_input('第二振动通道', min_value=0, value=1)
    if speed <= 0 or (upload.name.lower().endswith('.npy') and rate <= 0):
        st.info('请填写转速；NPY 文件还需填写采样率。')
        return
    if channel_a == channel_b:
        st.error('请选择两个不同的振动通道。')
        return
    if st.button('开始诊断', type='primary'):
        with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as f:
            f.write(upload.getvalue())
            path = Path(f.name)
        events = []
        progress = st.empty()
        try:
            with st.spinner('正在处理上传记录'):
                report = backend().diagnose_file(path, speed_hz=float(speed),
                    sample_rate=int(rate) if rate else None,
                    channel_map=[int(channel_a), int(channel_b)],
                    progress_cb=lambda event: (events.append(event), progress.caption(str(event.get('stage', 'processing')))))
            report['frontend_timestamp_utc'] = utc_now()
            report['frontend_upload_name'] = upload.name
            RUNS.mkdir(parents=True, exist_ok=True)
            (RUNS / f"final_{report['run_id']}.json").write_text(
                json.dumps(report, ensure_ascii=False, default=serial), encoding='utf-8')
            st.session_state.final_report = report
            st.session_state.final_signal_path = str(path)
        except Exception as exc:
            st.error(f'诊断失败：{exc}')
            path.unlink(missing_ok=True)
            return
    report = st.session_state.get('final_report')
    if not report:
        return
    st.subheader(f"诊断：{report['predicted_class']} · {report['agent_action']}")
    if speed > 35:
        st.warning('高转速诊断属于实验性研究结果，不支持无人值守运行决策。')
    probs = report['record_probabilities']
    st.plotly_chart(go.Figure(go.Bar(x=CLASSES, y=[probs[c] for c in CLASSES])), use_container_width=True)
    wp = report['window_predictions']
    matrix = np.asarray(wp['probs'])
    st.plotly_chart(go.Figure(go.Heatmap(z=matrix.T, y=CLASSES, zmin=0, zmax=1)), use_container_width=True)
    idx = st.slider('检视窗口', 0, len(matrix)-1, 0)
    st.write(dict(zip(CLASSES, matrix[idx].tolist())))
    starts = wp['window_starts']
    win_len = wp['window_length']
    fs = report['input_metadata']['sample_rate_hz']
    raw, _ = load_raw_signal_and_metadata(st.session_state.final_signal_path,
        sample_rate=int(rate) if rate else None, speed_hz=float(speed),
        channel_map=[int(channel_a), int(channel_b)])
    start = int(starts[idx]); end = min(start + int(win_len), len(raw))
    lo = max(0, start - int(win_len)); hi = min(len(raw), end + int(win_len))
    step = max(1, (hi-lo)//4000)
    fig = go.Figure()
    for ch in range(2):
        fig.add_trace(go.Scattergl(x=np.arange(lo, hi, step)/fs, y=raw[lo:hi:step, ch], name=f'CH{ch}'))
    fig.add_vrect(x0=start/fs, x1=end/fs, fillcolor='orange', opacity=.16, line_width=0)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f'所选窗口 {idx}：{start/fs:.3f}–{end/fs:.3f} s；橙色区域对应原始振动片段。')
    f, power = welch(raw[start:end, 0], fs=fs, nperseg=min(2048, end-start))
    st.plotly_chart(go.Figure(go.Scatter(x=f, y=power, mode='lines')).update_layout(
        xaxis_title='频率 / Hz', yaxis_title='功率谱密度'), use_container_width=True)
    u = report.get('predictive_uncertainty', {})
    e = report.get('parameter_uncertainty', {})
    series = {}
    if len(u.get('window_entropy_series', [])) == len(matrix):
        series['预测熵'] = u['window_entropy_series']
    if len(e.get('window_epistemic_mi_series', [])) == len(matrix):
        series['认知互信息'] = e['window_epistemic_mi_series']
    if series:
        fig = go.Figure()
        for label, vals in series.items(): fig.add_trace(go.Scatter(x=np.arange(len(vals)), y=vals, name=label))
        fig.add_vline(x=idx, line_color='orange')
        st.plotly_chart(fig, use_container_width=True)
    for title, section in [('预测不确定性', 'predictive_uncertainty'), ('参数不确定性', 'parameter_uncertainty'),
                           ('信号质量', 'signal_quality'), ('分支差异', 'branch_disagreement'),
                           ('记录风险', 'record_risk'), ('决策依据', 'decision_evidence')]:
        with st.expander(title):
            st.json(report.get(section))
    if report.get('warnings'):
        st.warning(str(report['warnings']))
    st.download_button('导出完整诊断 JSON', json.dumps(report, ensure_ascii=False, default=serial, indent=2),
                       file_name=f"diagnosis_{report['run_id']}.json", mime='application/json')


def _records():
    if not RUNS.exists(): return []
    result = []
    for path in sorted(RUNS.glob('final_*.json'), reverse=True):
        try: result.append(json.loads(path.read_text(encoding='utf-8')))
        except (OSError, ValueError): continue
    return result


def agent_page():
    st.title('智能 Agent 决策')
    records = _records()
    if not records:
        st.info('暂无最终模型诊断记录。请先在诊断工作台上传文件。')
        return
    selected = st.selectbox('诊断记录', records, format_func=lambda r: f"{r.get('frontend_upload_name')} · {r.get('frontend_timestamp_utc')}")
    st.metric('最终动作', selected['agent_action'])
    st.write('预测类别：', selected['predicted_class'])
    st.json(selected.get('decision_evidence'))
    st.json(selected.get('record_risk'))
    st.json(selected.get('branch_disagreement'))
    if selected['agent_action'] == 'HUMAN_REVIEW': st.warning('需要人工复核。')
    if selected['input_metadata'].get('rotational_speed_hz', 0) > 35:
        st.warning('高转速结果为实验性诊断。')


def history_page():
    st.title('诊断历史')
    records = _records()
    if not records:
        st.info('暂无最终模型诊断记录。')
        return
    st.dataframe([{'文件':r.get('frontend_upload_name'), '时间 UTC':r.get('frontend_timestamp_utc'),
                   '模型版本':r.get('model_version'), '预测':r.get('predicted_class'),
                   '动作':r.get('agent_action')} for r in records], use_container_width=True)
    selected = st.selectbox('查看和导出', records, format_func=lambda r: f"{r.get('frontend_upload_name')} · {r.get('run_id')}")
    st.json(selected)
    st.download_button('导出该记录 JSON', json.dumps(selected, ensure_ascii=False, indent=2),
                       file_name=f"diagnosis_{selected['run_id']}.json", mime='application/json')

"""风电齿轮箱智能诊断平台（Streamlit）。

启动：
    .pylibs/bin/streamlit.exe run app.py --server.port 8501
或：
    python -m streamlit run app.py --server.port 8501

功能：
1. 单文件诊断：上传/选择一段振动信号 → 切窗 → 校准后概率 → 熵/置信度 → 可信/复核
2. 批量与指标：查看某个实验的测试集/跨工况指标、可靠性图、风险—覆盖率曲线
3. 方法说明：口径与限制
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# .pylibs 里是独立安装的 streamlit 依赖，优先于系统包
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from windgear.data.mat_io import load_signal  # noqa: E402
from windgear.service import CLASS_NAMES_ZH, DiagnosisService  # noqa: E402
from windgear.uncertainty.scores import entropy_from_probs  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="风电齿轮箱智能诊断", page_icon="⚙️", layout="wide")


# --------------------------------------------------------------------------- #
# 资源加载
# --------------------------------------------------------------------------- #
def list_checkpoints() -> list[str]:
    pats = ["outputs/**/best.pt"]
    out: list[str] = []
    for p in pats:
        out += [str(p.relative_to(ROOT)) for p in ROOT.glob(p)]
    return sorted(out)


@st.cache_resource(show_spinner=False)
def load_service(ckpt: str, temperature: float, threshold: float,
                 aggregation: str, smooth: bool) -> DiagnosisService:
    return DiagnosisService(ROOT / ckpt, temperature=temperature,
                            threshold=threshold, aggregation=aggregation,
                            smooth_windows=smooth)


@st.cache_data(show_spinner=False)
def read_metrics(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner="正在读取信号…", max_entries=12)
def load_array(path_str: str) -> np.ndarray:
    """按路径缓存信号（466 MB 的 .MAT 只解析一次）。"""
    path = ROOT / path_str
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif suffix in (".mat", ".csv", ".txt"):
        arr = load_signal(path)
    else:
        raise ValueError(f"不支持的格式：{suffix}")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:           # [C, L] -> 取第一通道
        arr = arr[0]
    return arr.ravel()


def load_upload(name: str, data: bytes) -> np.ndarray:
    suffix = Path(name).suffix.lower()
    if suffix == ".npy":
        arr = np.load(io.BytesIO(data), allow_pickle=False)
    elif suffix in (".csv", ".txt"):
        arr = np.loadtxt(io.StringIO(data.decode("utf-8", "ignore")), delimiter=",")
    elif suffix == ".mat":
        tmp = ROOT / ".tmp" / f"upload{Path(name).suffix}"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        arr = load_signal(tmp)
    else:
        raise ValueError(f"不支持的格式：{suffix}")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[0]
    return arr.ravel()


def fig_waveform(sig: np.ndarray, fs: int, max_points: int = 4000):
    fig, ax = plt.subplots(figsize=(10, 2.4), dpi=110)
    step = max(1, len(sig) // max_points)
    t = np.arange(0, len(sig), step) / fs
    ax.plot(t, sig[::step], lw=0.6, color="#1f77b4")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("幅值")
    ax.set_title("原始振动信号（下采样显示）")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_probs(probs: np.ndarray, names: list[str], title: str):
    order = np.argsort(probs)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=110)
    ax.barh([CLASS_NAMES_ZH.get(names[i], names[i]) for i in order[::-1]],
            probs[order][::-1], color="#2ca02c", alpha=0.85)
    ax.set_xlim(0, 1)
    ax.set_xlabel("校准后概率")
    ax.set_title(title)
    for i, v in enumerate(probs[order][::-1]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def fig_uncertainty_heatmap(probs: np.ndarray, names: list[str]):
    fig, ax = plt.subplots(figsize=(10, 2.8), dpi=110)
    im = ax.imshow(probs.T, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([CLASS_NAMES_ZH.get(n, n) for n in names], fontsize=8)
    ax.set_xlabel("窗口序号")
    ax.set_title("逐窗口概率（亮 = 高）")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# 侧边栏：模型与决策参数
# --------------------------------------------------------------------------- #
ckpts = list_checkpoints()
if not ckpts:
    st.error("没有找到任何模型（outputs/**/best.pt），请先运行 scripts/run_experiment.py")
    st.stop()

with st.sidebar:
    st.title("⚙️ 诊断平台")
    ckpt = st.selectbox("模型检查点", ckpts, index=len(ckpts) - 1)
    run_dir = ROOT / Path(ckpt).parent
    metrics = None
    if (run_dir / "metrics.json").exists():
        try:
            metrics = read_metrics(str((run_dir / "metrics.json").relative_to(ROOT)))
        except Exception:  # noqa: BLE001
            metrics = None

    default_t = float(metrics.get("temperature", 1.0)) if metrics else 1.0
    default_tau = float(metrics.get("threshold", {}).get("threshold", 0.5)) if metrics else 0.5
    st.caption(f"校准温度自动读取：T = {default_t:.3f}；阈值 τ = {default_tau:.3f}")
    temperature = st.number_input("温度 T", min_value=0.05, max_value=20.0,
                                  value=round(default_t, 3), step=0.01)
    threshold = st.number_input("复核阈值 τ（熵，nats）", min_value=0.0, max_value=5.0,
                                value=round(default_tau, 3), step=0.005)
    aggregation = st.selectbox("记录级聚合", ["mean", "gate"],
                               help="gate = 按不确定性加权（域内略好，跨工况略差）")
    smooth = st.toggle("窗口门控平滑", value=True,
                       help="不确定窗口向相邻窗口借信息（实测 +0.6~1.5 点）")

service = load_service(ckpt, temperature, threshold, aggregation, smooth)
info = service.describe()

tab1, tab2, tab3 = st.tabs(["🔍 单文件诊断", "📊 批量与指标", "📖 方法说明"])

# --------------------------------------------------------------------------- #
# Tab 1：单文件诊断
# --------------------------------------------------------------------------- #
with tab1:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("输入信号")
        source = st.radio("来源", ["示例文件", "上传文件"], horizontal=True)
        sig = None
        shown_name = ""
        if source == "示例文件":
            real = sorted(str(p.relative_to(ROOT))
                          for p in (ROOT / "data/wt_planetary").glob("**/*.MAT"))
            synth = sorted(str(p.relative_to(ROOT))
                           for p in (ROOT / "data/synthetic/test").glob("**/*.npy"))
            cands = real + synth[:120]
            if cands:
                pick = st.selectbox("选择一段记录", cands)
                sig = load_array(pick)
                shown_name = Path(pick).name
            else:
                st.info("data/ 下还没有信号文件，请上传")
        else:
            up = st.file_uploader("上传 .npy / .mat / .csv",
                                  type=["npy", "mat", "csv", "txt"])
            if up is not None:
                try:
                    sig = load_upload(up.name, up.getvalue())
                    shown_name = up.name
                except Exception as exc:  # noqa: BLE001
                    st.error(f"读取失败：{exc}")

        if sig is not None:
            st.caption(f"长度 {len(sig):,} 点；按 48 kHz 约 {len(sig) / 48000:.1f} s；"
                       f"模型窗口 {info['window_length']} 点")
            if st.button("开始诊断", type="primary", width="stretch"):
                st.session_state["sig"] = sig
                st.session_state["name"] = shown_name
            if "sig" in st.session_state and st.session_state.get("name") == shown_name:
                use = st.session_state["sig"]
            else:
                use = None
        else:
            use = None

    with right:
        st.subheader("信号波形")
        if sig is not None:
            st.pyplot(fig_waveform(sig, 48000), width="stretch")
        else:
            st.caption("先选择或上传一段信号")

    st.divider()
    if use is not None:
        res = service.predict_signal(use)
        names = info["class_names"]
        pred_idx = int(res["aggregate_prediction"])
        probs = np.asarray(res["mean_probabilities"])
        agg_ent = float(res["aggregate_entropy"])
        review = res["aggregate_decision"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("诊断结论", CLASS_NAMES_ZH.get(names[pred_idx], names[pred_idx]),
                  f"概率 {probs[pred_idx]:.3f}")
        c2.metric("记录级熵", f"{agg_ent:.3f} nats", f"阈值 {threshold:.3f}")
        c3.metric("高不确定窗口占比", f"{res['high_uncertainty_ratio'] * 100:.1f}%")
        c4.metric("系统判断", review,
                  "人工复核" if review == "建议人工复核" else "自动通过", delta_color="inverse")

        b1, b2 = st.columns([1, 1])
        with b1:
            st.pyplot(fig_probs(probs, names, "记录级平均概率"), width="stretch")
        with b2:
            st.pyplot(fig_uncertainty_heatmap(np.asarray(res["probabilities"]), names),
                      width="stretch")

        st.subheader("窗口级明细")
        unc = np.asarray(res["uncertainty"])
        win_df = pd.DataFrame({
            "窗口": np.arange(len(unc)),
            "预测": [CLASS_NAMES_ZH.get(n, n) for n in res["pred_names_zh"]],
            "置信度": np.round(np.asarray(res["confidence"]), 4),
            "预测熵": np.round(np.asarray(res["entropy"]), 4),
            "决策": res["decision"],
        })
        if "aleatoric_uncertainty" in res:
            win_df["数据不确定性"] = np.round(np.asarray(res["aleatoric_uncertainty"]), 4)
            win_df["模型不确定性"] = np.round(np.asarray(res["epistemic_uncertainty"]), 4)
            win_df["特征门控权重"] = np.round(np.asarray(res["gate_weight"]), 4)
        st.dataframe(win_df, width="stretch", height=260,
                     column_config={"预测熵": st.column_config.ProgressColumn(
                         "预测熵", min_value=0.0, max_value=float(max(1.0, unc.max())))})

        export = {
            "file": shown_name,
            "model": info["model"],
            "temperature": temperature,
            "threshold": threshold,
            "prediction": names[pred_idx],
            "probability": float(probs[pred_idx]),
            "entropy": agg_ent,
            "decision": review,
            "n_windows": int(res["n_windows"]),
        }
        if "aleatoric_uncertainty" in res:
            export.update({
                "mean_aleatoric_uncertainty": float(np.mean(res["aleatoric_uncertainty"])),
                "mean_epistemic_uncertainty": float(np.mean(res["epistemic_uncertainty"])),
                "mean_gate_weight": float(np.mean(res["gate_weight"])),
            })
        st.download_button("下载诊断结果（JSON）",
                           json.dumps(export, ensure_ascii=False, indent=2).encode("utf-8"),
                           file_name=f"diagnosis_{Path(shown_name).stem}.json",
                           mime="application/json")
    else:
        st.info("选择示例或上传信号后，点击「开始诊断」")

# --------------------------------------------------------------------------- #
# Tab 2：批量与指标
# --------------------------------------------------------------------------- #
with tab2:
    st.subheader("当前实验的指标")
    if metrics is None:
        st.info("该检查点没有 metrics.json")
    else:
        rows = []
        for split, label in (("test", "测试集"), ("ood", "跨工况/域外")):
            block = metrics.get(split)
            if not block:
                continue
            for ver in ("V0", "V2"):
                m = block.get(ver, {})
                rows.append({
                    "划分": label,
                    "版本": "原始 softmax" if ver == "V0" else "校准 + 熵",
                    "准确率": round(m.get("accuracy", float("nan")), 4),
                    "ECE": round(m.get("ece", float("nan")), 4),
                    "NLL": round(m.get("nll", float("nan")), 4),
                    "AURC": round(m.get("aurc", float("nan")), 4),
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        sel = (metrics.get("test") or {}).get("selective") or {}
        if sel:
            st.caption(f"按阈值 τ 决策后的覆盖率 {sel.get('coverage', float('nan')):.3f}，"
                       f"选择性风险 {sel.get('selective_risk', float('nan')):.4f}，"
                       f"选择性准确率 {sel.get('selective_accuracy', float('nan')):.4f}")

    figs = sorted(p.name for p in run_dir.glob("*.png"))
    if figs:
        st.subheader("诊断图")
        cols = st.columns(2)
        for i, f in enumerate(figs):
            with cols[i % 2]:
                st.image(str(run_dir / f), caption=f, width="stretch")

    st.divider()
    st.subheader("批量诊断")
    with st.expander("选择多条记录（最多 10 条）", expanded=False):
        real = sorted(str(p.relative_to(ROOT))
                      for p in (ROOT / "data/wt_planetary").glob("**/*.MAT"))
        picks = st.multiselect("记录", real, default=real[:2], max_selections=10)
        if picks and st.button("运行批量诊断"):
            rows = []
            bar = st.progress(0.0, text="诊断中…")
            for i, p in enumerate(picks):
                res = service.predict_signal(load_array(p))
                probs = np.asarray(res["mean_probabilities"])
                k = int(res["aggregate_prediction"])
                rows.append({
                    "文件": Path(p).name,
                    "预测": CLASS_NAMES_ZH.get(info["class_names"][k], info["class_names"][k]),
                    "概率": round(float(probs[k]), 4),
                    "记录熵": round(float(res["aggregate_entropy"]), 4),
                    "高不确定窗口": round(float(res["high_uncertainty_ratio"]), 3),
                    "判断": res["aggregate_decision"],
                })
                bar.progress((i + 1) / len(picks), text=f"诊断中… {i + 1}/{len(picks)}")
            bar.empty()
            df = pd.DataFrame(rows)
            st.dataframe(df, width="stretch", hide_index=True)
            st.download_button("下载批量结果（CSV）",
                               df.to_csv(index=False).encode("utf-8-sig"),
                               file_name="batch_diagnosis.csv", mime="text/csv")

    summary = ROOT / "outputs/synthetic_demo/summary.csv"
    if summary.exists():
        st.subheader("多模型对比（synthetic_demo）")
        st.dataframe(pd.read_csv(summary), width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# Tab 3：方法说明
# --------------------------------------------------------------------------- #
with tab3:
    st.markdown("""
### 这条链路做了什么

1. **切窗**：2048 点（42.7 ms）、步长 1024，逐窗标准化，消除幅值差异。
2. **分类**：CNN1D / ResNet1D / CAResNet（官方 TF 结构逐层对照）。
3. **校准**：在校准集上拟合温度 T（默认 NLL 目标，可切换 ECE 目标 / 逐类偏置）。
4. **不确定性**：预测熵 `H(p)`（自然对数），越大越不确定；
   另有 MSP / Margin / Energy 可选。
5. **决策**：`H ≤ τ` 接受，否则**建议人工复核**；τ 由校准集按目标覆盖率（默认 80%）选出。
6. **记录级聚合**：默认等权平均；可选 `gate`（按 `1-熵` 加权）与窗口门控平滑。

### 口径与限制

* 当前展示的是**仿真数据**上训练的模型（`outputs/synthetic_demo`），
  真实数据模型训练完成后会出现在检查点下拉框中（`outputs/wt_real`）。
* 熵只能反映"模型不确定"，**不能检测工况漂移**：35 r/s 的跨工况检测 AUROC 仅 0.60–0.75，
  工程上应另做输入侧转速/频谱漂移检测。
* 记录级阈值目前沿用窗口级 τ，属于启发式；严格做法是对记录级分数单独校准。
* 概率只在"与训练同分布"时可信；跨工况请先看 `test_ood` 指标。

详见 `reports/uncertainty_report.md` 与 `reports/paper_inspired_improvements.md`。
""")

st.caption(f"模型：{info['model']}（{info['n_params']:,} 参数） · "
           f"设备：{info['device']} · 类别：{', '.join(info['class_names'])}")

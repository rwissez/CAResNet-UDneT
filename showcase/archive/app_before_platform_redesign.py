"""风电齿轮箱跨工况诊断 · 答辩展示前端（Streamlit）。

    python showcase/run.py          # http://localhost:8502
    python showcase/run.py --port 8600

页面：一页纸 / 研究路线 / 核心结果 / 系统架构 / 在线诊断 / 答辩问答
数据：presentation_materials + 本机 M5 权重 + 打包的 5 秒示例信号（开箱即用）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BLUE, ORANGE, GREEN, RED, GREY = "#2f5fa8", "#d95f02", "#2e7d32", "#c62828", "#666666"

st.set_page_config(page_title="风电齿轮箱诊断 · 答辩展示", page_icon="🌬️",
                   layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
  html, body, [class*="css"] {font-size: 16.5px;}
  .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px;}
  h1 {font-size: 34px !important; letter-spacing: .2px;}
  h2 {font-size: 25px !important; margin-top: 1.1rem !important;}
  h3 {font-size: 19px !important;}
  .hero {background: linear-gradient(120deg,#eef3fb 0%,#fdf1e7 100%);
         border:1px solid #e3e3ee; border-radius:18px; padding:26px 30px; margin-bottom:16px;}
  .hero h1 {margin:0 0 8px 0;}
  .hero p {margin:0; color:#4a4a55; font-size:16.5px; line-height:1.75;}
  .card {background:#fff; border:1px solid #e8e8ef; border-radius:16px; padding:18px 20px;
         box-shadow:0 1px 4px rgba(20,20,40,.05); height:100%;}
  .card .k {font-size:13.5px; color:#6b6b78; letter-spacing:.3px;}
  .card .v {font-size:33px; font-weight:800; color:#15151c; line-height:1.2; margin-top:4px;}
  .card .s {font-size:13px; color:#8a8a97; margin-top:2px;}
  .kpi-new {border-color:#f0c9a8; background:linear-gradient(180deg,#fff8f2 0%,#fff 60%);}
  .pill {display:inline-block; padding:3px 11px; border-radius:999px; font-size:13px;
         font-weight:700; margin-right:6px;}
  .pill.ok {background:#e8f5e9; color:#1b5e20;}
  .pill.warn {background:#fff3e0; color:#b45309;}
  .pill.bad {background:#fdecea; color:#b71c1c;}
  .pill.info {background:#e8eef8; color:#1e3f73;}
  .note {background:#f7f8fc; border-left:5px solid #2f5fa8; padding:12px 16px;
         border-radius:8px; color:#2b2b33; font-size:15px; line-height:1.8;}
  .warnbox {background:#fffaf3; border-left:5px solid #d95f02;}
  .sec {display:flex; align-items:baseline; gap:10px; margin:6px 0 10px 0;}
  .sec .n {font-size:13px; font-weight:800; color:#fff; background:#2f5fa8;
           border-radius:8px; padding:3px 9px;}
  .chip {display:inline-block; border:1px solid #e0e3ee; background:#fff; border-radius:12px;
         padding:10px 14px; margin:5px 6px 5px 0; font-size:14px; color:#2b2b33;}
  .chip b {color:#2f5fa8; margin-right:6px;}
  .chip.neg {border-color:#f3c9c4; background:#fff7f6;}
  .small {color:#7a7a88; font-size:13px;}
  .foot {color:#8a8a97; font-size:12.5px; border-top:1px solid #ececf3; padding-top:10px;
         margin-top:26px;}
  section[data-testid="stSidebar"] {background:#fbfbfe;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

CLASS_ZH = {"healthy": "健康", "broken": "断齿", "missing_tooth": "缺齿",
            "root_crack": "齿根裂纹", "wear": "齿面磨损"}


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def defense() -> dict:
    return load_json(str(HERE / "data" / "defense.json"))


def section(no: str, title: str, sub: str = "") -> None:
    st.markdown(f'<div class="sec"><span class="n">{no}</span>'
                f'<span style="font-size:25px;font-weight:700">{title}</span></div>',
                unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="small" style="margin:-4px 0 12px 2px">{sub}</div>',
                    unsafe_allow_html=True)


def kpi(col, label: str, value: str, note: str, new: bool = False) -> None:
    cls = "card kpi-new" if new else "card"
    col.markdown(f'<div class="{cls}"><div class="k">{label}</div>'
                 f'<div class="v">{value}</div><div class="s">{note}</div></div>',
                 unsafe_allow_html=True)


def show_fig(fig, cap: str = "") -> None:
    st.pyplot(fig, width="stretch")
    if cap:
        st.caption(cap)
    plt.close(fig)


def img(path: Path, cap: str = "") -> None:
    if path.exists():
        st.image(str(path), width="stretch")
        if cap:
            st.caption(cap)
    else:
        st.info(f"缺少图片：{path.name}（运行 `python showcase/make_figs.py`）")


# --------------------------------------------------------------------------- #
# 1. 一页纸
# --------------------------------------------------------------------------- #
def page_cover(d: dict) -> None:
    st.markdown(
        '<div class="hero"><h1>风电齿轮箱跨工况故障诊断</h1>'
        '<p>从「能不能分类」到「这个结论能不能信」。<br>'
        '主跨工况协议下比较波形分支、物理分支与融合策略，并把「自动接收 / 请求人工」'
        '独立到记录级决策层。</p></div>', unsafe_allow_html=True)

    cols = st.columns(4, gap="medium")
    for c, k in zip(cols, d.get("kpis", [])):
        kpi(c, k["label"], k["value"], k["note"], new=k.get("tone") == "new")

    st.write("")
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.markdown('<div class="card"><div class="k">问题</div>'
                '<div style="font-size:15.5px;line-height:1.85;margin-top:8px">'
                '现场不只需要一个类别：<b>这个诊断可不可信</b>、'
                '<b>什么时候该交给人工</b>，同样要给出证据。</div></div>',
                unsafe_allow_html=True)
    c2.markdown('<div class="card"><div class="k">做法</div>'
                '<div style="font-size:15.5px;line-height:1.85;margin-top:8px">'
                '波形分支（CAResNet）+ 物理分支（阶次 / 三频带证据）；'
                '比较学习型门控与<b>类条件路由</b>；决策放到记录级。</div></div>',
                unsafe_allow_html=True)
    c3.markdown('<div class="card"><div class="k">结论</div>'
                '<div style="font-size:15.5px;line-height:1.85;margin-top:8px">'
                '不确定性门控<b>没有</b>稳定增益；物理分支在跨工况上类条件互补；'
                '路由把 OOD 窗口从 53.8% 提到 81.7%（探索性）。</div></div>',
                unsafe_allow_html=True)

    st.write("")
    p = d.get("protocol", {})
    st.markdown(
        f'<div class="note"><b>数据与协议</b>：{p.get("data","")}。<br>'
        f'<b>主协议</b>：{p.get("main","")}。<br>'
        f'<b>历史协议</b>：{p.get("history","")}。<br>'
        f'<b>单位</b>：{p.get("unit","")}。</div>', unsafe_allow_html=True)

    with st.expander("6 分钟讲述稿（点击展开，可直接照读）", expanded=False):
        for para in d.get("script", []):
            if para.startswith("##"):
                st.markdown(f"**{para.lstrip('# ')}**")
            else:
                st.markdown(para)

    st.write("")
    section("00", "演示动线（建议 8 分钟）",
            "每页只讲一句话，剩下的时间用来点开图和数据。")
    steps = [
        ("① 一页纸", "问题 + 四个数字 + 协议", "说明为什么不是只刷准确率"),
        ("② 研究路线", "001→023 四段主线", "强调 003/021 的负结果也是结论"),
        ("③ 核心结果", "W / P / 门控 / 路由", "这页是答辩的核心证据"),
        ("④ 系统架构", "双分支 + 路由 + 记录级决策", "讲清楚现在的系统边界"),
        ("⑤ 在线诊断", "真跑一个文件", "展示不确定性分解与拒判"),
        ("⑥ 答辩问答", "12 个预设问题", "口径、协议、可讲/不可讲"),
    ]
    cols = st.columns(3, gap="medium")
    for i, (a, b, c) in enumerate(steps):
        cols[i % 3].markdown(
            f'<div class="card" style="margin-bottom:12px"><div class="k">{a}</div>'
            f'<div style="font-size:16px;font-weight:700;margin:6px 0 4px">{b}</div>'
            f'<div class="s">{c}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="foot">提示：按 F11 全屏；字号已按投影放大；'
                '所有数字都标注了协议与单位，窗口数不等于独立样本。</div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# 2. 研究路线
# --------------------------------------------------------------------------- #
def page_route(d: dict) -> None:
    st.markdown("# 研究路线：001 → 023")
    st.markdown('<div class="small">四段主线，23 个阶段。负结果同样是要讲的结论：'
                'UDNet 的重建/FEM/学习型门控没有在跨工况上形成稳定收益。</div>',
                unsafe_allow_html=True)

    negative = {"003": "提升 OOD 但降低 test，联合验收未通过",
                "021": "探索性结论，需 300 窗口确认"}

    for i, ph in enumerate(d.get("phases", []), 1):
        st.markdown(f"### {ph['name']}")
        st.markdown(f'<div class="small" style="margin-top:-8px">{ph["note"]}</div>',
                    unsafe_allow_html=True)
        chips = []
        for s in ph["stages"]:
            neg = " neg" if s["id"] in negative else ""
            chips.append(f'<span class="chip{neg}"><b>{s["id"]}</b>{s["title"]}</span>')
        st.markdown("".join(chips), unsafe_allow_html=True)
        if ph["stages"] and ph["stages"][0]["id"] in negative:
            pass
        st.write("")

    st.markdown(
        '<div class="note warnbox"><b>阶段结论（可直接讲）</b>：我们试过 UDNet 的波形重建、'
        'FEM 特征修正和学习型特征门控，在跨工况分类上没有稳定收益，因此从分类主线降级；'
        '不确定性分解与校准的思想保留到记录级决策做候选。物理分支显示出<b>类条件互补</b>，'
        '但它的置信度不能直接用来加权——所以我们改用固定的类条件路由，并把它当作候选策略，'
        '等 300 窗口复跑后再定性。</div>', unsafe_allow_html=True)

    st.markdown("### 每个阶段在做什么")
    rows = []
    for ph in d.get("phases", []):
        for s in ph["stages"]:
            rows.append({"阶段": s["id"], "方向": ph["name"].split(" · ")[0],
                         "内容": s["title"],
                         "备注": negative.get(s["id"], "")})
    st.dataframe(rows, width="stretch", hide_index=True)


# --------------------------------------------------------------------------- #
# 3. 核心结果
# --------------------------------------------------------------------------- #
def _route_chart(d: dict):
    rows = [r for r in d.get("metrics", [])
            if r.get("实验") == "021" and r.get("划分") == "test_ood"
            and r.get("指标") in ("Window accuracy", "Wear recall", "File accuracy")]
    if not rows:
        return None
    methods = ["W_only", "P_only", "confidence_gate", "P_fault3"]
    label = {"W_only": "W 波形", "P_only": "P 物理",
             "confidence_gate": "置信度门控", "P_fault3": "类条件路由"}
    acc = {r["方法"]: float(r["值"]) for r in rows if r["指标"] == "Window accuracy"}
    wear = {r["方法"]: float(r["值"]) for r in rows if r["指标"] == "Wear recall"}
    file_acc = {r["方法"]: float(r["值"]) for r in rows if r["指标"] == "File accuracy"}
    methods = [m for m in methods if m in acc]
    if not methods:
        return None

    fig, ax = plt.subplots(figsize=(10.4, 4.0), dpi=150)
    x = np.arange(len(methods))
    colors = [BLUE, ORANGE, "#9aa8c0", GREEN]
    bars = ax.bar(x, [acc[m] for m in methods], 0.52, color=colors[:len(methods)])
    for b, m in zip(bars, methods):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .015,
                f"{acc[m]*100:.1f}%", ha="center", fontsize=12, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() / 2,
                f"wear {wear.get(m, 0)*100:.1f}%\n文件 {file_acc.get(m, 0)*100:.0f}%",
                ha="center", va="center", fontsize=9.5, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels([label[m] for m in methods], fontsize=12)
    ax.set_ylabel("OOD 窗口准确率", fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.axhline(acc.get("W_only", 0), ls="--", lw=1, color=BLUE, alpha=.6)
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("021：OOD（工况 2）窗口准确率 —— 门控没迁移，类条件路由才有效",
                 fontsize=13, pad=12)
    return fig


def page_results(d: dict) -> None:
    st.markdown("# 核心结果")
    st.markdown('<div class="small">先看一个对比：同样的两个分支，'
                '换一种融合方式，OOD 差了 24 个点。</div>', unsafe_allow_html=True)

    cols = st.columns(4, gap="medium")
    for c, k in zip(cols, d.get("kpis", [])):
        kpi(c, k["label"], k["value"], k["note"], new=k.get("tone") == "new")

    st.write("")
    fig = _route_chart(d)
    if fig is not None:
        show_fig(fig, "数据：021，每文件 24 个对齐窗口，OOD 10 条原始记录；"
                      "该 test/OOD 此前已查看，属探索性结果。"
                      "虚线为波形分支水平。")

    st.markdown(
        '<div class="note"><b>怎么讲这三根柱子</b>：'
        '波形分支 W 在 OOD 只有 53.8%，物理分支 P 有 71.7% 但把 test 拉低；'
        '按置信度加权的门控只有 57.1%（门控没迁移）；'
        '而按两分支的类别专长做固定路由（P 判为 broken / missing_tooth / wear 时用 P）'
        '到 81.7%，文件级 8/10，相对 W 修复 69 个窗口、伤害 2 个。</div>',
        unsafe_allow_html=True)

    section("01", "六个协议下的主结果", "不同协议不能混比；每条都标注证据级别。")
    rows = d.get("metrics", [])
    exps = sorted({r["实验"] for r in rows})
    c1, c2, c3 = st.columns([1.1, 1.1, 1.6])
    pick_exp = c1.multiselect("实验", exps, default=exps)
    splits = sorted({r["划分"] for r in rows})
    pick_split = c2.multiselect("划分", splits, default=[])
    only_key = c3.checkbox("只看 Accuracy / Macro-F1 / Window accuracy", value=True)

    view = []
    for r in rows:
        if r["实验"] not in pick_exp:
            continue
        if pick_split and r["划分"] not in pick_split:
            continue
        if only_key and r["指标"] not in ("Accuracy", "Macro-F1", "Window accuracy",
                                          "File accuracy", "Wear recall"):
            continue
        v = r["值"]
        try:
            v = f"{float(v):.4f}"
        except Exception:
            pass
        view.append({"实验": r["实验"], "协议": r["协议"], "划分": r["划分"],
                     "方法": r["方法"], "指标": r["指标"], "值": v,
                     "n_files": r["n_files"], "n_windows": r["n_windows"],
                     "证据级别": r["证据级别"]})
    st.dataframe(view, width="stretch", hide_index=True, height=320)

    section("02", "官方图表", "presentation_materials 里已经定稿的 7 张图。")
    charts = d.get("charts", [])
    if charts:
        names = [f"{c['num']} · {c['title']}" for c in charts]
        pick = st.selectbox("选择图表", names, label_visibility="collapsed")
        item = charts[names.index(pick)]
        chart_p = HERE / "assets" / "charts" / item["file"]
        if not chart_p.exists():
            chart_p = ROOT / "presentation_materials" / "03_图表" / item["file"]
        img(chart_p)

    section("03", "结论边界（这一页最容易被打断）",
            "讲之前先看：哪些能说，哪些不能说。")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**可以讲（带限定）**")
        for x in d.get("can_say", []):
            st.markdown(f"- {x}")
    with right:
        st.markdown("**不能讲**")
        for x in d.get("cannot_say", []):
            st.markdown(f"- :red[{x}]")


# --------------------------------------------------------------------------- #
# 4. 系统架构
# --------------------------------------------------------------------------- #
def page_system(d: dict) -> None:
    st.markdown("# 系统架构")
    st.markdown('<div class="small">最终形态：波形分支 + 物理分支 + 类条件路由 + 记录级决策。'
                '不确定性不再当融合权重，而是当「要不要问人」的证据。</div>',
                unsafe_allow_html=True)
    img(HERE / "assets" / "arch_final.png")

    section("01", "四个模块")
    rows = [
        ("波形分支 W", "CAResNet（ResECA，通道拼接）", "40-file：test 64.9% / OOD 56.0%；能判别 root_crack 等类别", "强项类别"),
        ("物理分支 P", "转速 ch2 → 阶次对齐 → 三频带证据", "OOD 71.7%、wear recall 66.7%；但同类别的 test 表现不如 W", "强项类别"),
        ("类条件路由 R", "固定规则：P 判 broken / missing_tooth / wear 用 P，否则用 W", "OOD 窗口 81.7%、文件 8/10；修复 69、伤害 2", "工程策略，非新算法"),
        ("记录级决策 022", "聚合窗口结果 + 分支分歧 + 漂移 + 物理有效性", "输出 Diagnosis JSON：自动接收 / 请求人工；阈值待风险—覆盖率验证", "仍在设计"),
        ("不确定性（降级）", "温度缩放、熵、偶然/认知分解", "保留为候选证据；若不能改善风险—覆盖率则删除", "候选"),
    ]
    st.dataframe([{"模块": a, "实现": b, "现状": c, "定位": e} for a, b, c, e in rows],
                 width="stretch", hide_index=True)

    section("02", "和 UDNet 那条线的关系", "被问到的概率很高，先给答案。")
    st.markdown(
        '<div class="note warnbox">UDNet 的波形重建、FEM 特征修正、学习型特征门控'
        '<b>已从分类主线降级</b>：现有结果没有证明稳定增益（003 提升了 OOD 但降低 test，'
        '联合验收未通过）。不确定性分解与校准的思想保留，作为 022 记录级决策的候选证据；'
        '如果它们不能改善风险—覆盖率，也会从最终系统里删掉。</div>',
        unsafe_allow_html=True)

    section("03", "当前边界", "这些问题答不上来就会被追问。")
    for x in d.get("limits", []):
        st.markdown(f"- {x}")


# --------------------------------------------------------------------------- #
# 5. 在线诊断
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="加载模型…")
def load_service(ckpt: str):
    from windgear.service import DiagnosisService
    return DiagnosisService(ckpt, device="auto")


@st.cache_data(show_spinner=False)
def load_demo_signal(path: str) -> np.ndarray:
    return np.load(path)


def page_demo(d: dict) -> None:
    st.markdown("# 在线诊断（真实推理）")
    st.markdown('<div class="small">用打包好的 M5 权重和 5 秒真实信号现场跑：'
                '逐窗概率、偶然/认知不确定性、以及「是否建议人工复核」。</div>',
                unsafe_allow_html=True)

    model_p = HERE / "assets" / "model" / "caresnet_ud_m5_best.pt"
    meta_p = HERE / "assets" / "model" / "caresnet_ud_m5_metrics.json"
    demo_dir = HERE / "assets" / "demo_data"

    if not model_p.exists():
        st.error("缺少打包权重 showcase/assets/model/caresnet_ud_m5_best.pt")
        return

    try:
        import torch  # noqa: F401
    except Exception:
        st.warning("这台机器没有装 torch，「在线诊断」无法运行；"
                   "其余五个页面正常。装 CPU 版即可：\n\n"
                   "`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`")
        st.image(str(HERE / "assets" / "arch_ud.png"), width="stretch")
        return

    meta = load_json(str(meta_p))
    t0 = float((meta.get("calibration") or {}).get("temperature") or 2.21)
    tau0 = float((meta.get("threshold") or {}).get("threshold") or 0.91)

    left, right = st.columns([1, 2.3], gap="large")
    with left:
        st.markdown("**模型与后处理**")
        st.markdown(f'<div class="small">CAResNet-UD（M5）· 1.47M 参数<br>'
                    f'test 65.4% · ECE 31.2%→14.1%</div>', unsafe_allow_html=True)
        temperature = st.number_input("温度 T", 0.5, 8.0, round(t0, 2), 0.05,
                                      help="calib 上拟合的值；1.0 表示不校准")
        threshold = st.slider("阈值 τ（熵）", 0.0, 1.6, float(min(max(tau0, 0), 1.6)), 0.02,
                              help="熵 ≤ τ 视为可信；熵范围 [0, ln 5 ≈ 1.61]")
        agg = st.selectbox("记录级聚合", ["gate", "mean"],
                           help="gate = 按 1−û 加权；mean = 等权")
        smooth = st.checkbox("门控邻域平滑", value=True)

    with right:
        st.markdown("**输入**")
        files = sorted(demo_dir.glob("*.npy")) if demo_dir.exists() else []
        src = st.radio("来源", ["打包示例（5 s 真实信号）", "上传文件"],
                       horizontal=True, label_visibility="collapsed")
        signal, name, truth = None, "", ""
        if src.startswith("打包"):
            if files:
                f = st.selectbox("示例", files,
                                 format_func=lambda p: p.stem.replace("__", " · "))
                name = f.stem
                truth = f.stem.split("__")[0]
            else:
                st.warning("示例目录为空：showcase/assets/demo_data")
        else:
            up = st.file_uploader("上传 .npy（单通道振动）/ .MAT", type=["npy", "mat", "MAT"])
            if up is not None:
                name = up.name
                try:
                    if up.name.lower().endswith(".npy"):
                        import io
                        signal = np.load(io.BytesIO(up.read()))
                    else:
                        tmp = HERE / ".upload.mat"
                        tmp.write_bytes(up.read())
                        from windgear.data.mat_io import load_signal
                        sig = np.asarray(load_signal(tmp), dtype=np.float32)
                        signal = sig[0] if sig.ndim > 1 else sig
                except Exception as exc:
                    st.error(f"读取失败：{exc}")

    run = st.button("开始诊断", type="primary", width="stretch")

    if run:
        try:
            t_load = time.time()
            svc = load_service(str(model_p))
            svc.set_calibration(float(temperature), float(threshold))
            svc.aggregation, svc.smooth_windows = agg, bool(smooth)
            sig = (load_demo_signal(str(files[[p.stem for p in files].index(name)]))
                   if signal is None else signal)
            sig = np.asarray(sig, dtype=np.float32).squeeze()
            t1 = time.time()
            out = svc.predict_signal(sig)
            st.session_state["diag"] = {
                "name": name, "truth": truth, "desc": svc.describe(),
                "probs": out["probabilities"], "ent": out["entropy"],
                "alea": out.get("aleatoric_uncertainty"),
                "epi": out.get("epistemic_uncertainty"),
                "gate": out.get("gate_weight"),
                "mean_prob": out["mean_probabilities"],
                "agg_name": out["aggregate_prediction_name"],
                "agg_ent": float(out["aggregate_entropy"]),
                "decision": out["aggregate_decision"],
                "high": float(out["high_uncertainty_ratio"]),
                "n": int(out["n_windows"]),
                "secs": time.time() - t1, "load_secs": t1 - t_load,
            }
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)

    r = st.session_state.get("diag")
    if not r:
        st.markdown('<div class="note">点「开始诊断」跑一次。默认 5 秒信号约 200 个窗口，'
                    'GPU 上 1–2 秒出结果；没有 GPU 会自动用 CPU，稍慢。</div>',
                    unsafe_allow_html=True)
        return

    st.divider()
    ok = r["decision"] == "可信诊断"
    st.markdown(
        f'<span class="pill {"ok" if ok else "bad"}">{r["decision"]}</span>'
        f'<span class="pill info">{r["n"]} 窗口</span>'
        f'<span class="small">记录级预测 <b>{CLASS_ZH.get(r["agg_name"], r["agg_name"])}</b>'
        f'（{r["agg_name"]}） · 记录熵 {r["agg_ent"]:.3f} · '
        f'高不确定窗口 {r["high"]*100:.0f}% · 推理 {r["secs"]:.2f}s</span>',
        unsafe_allow_html=True)
    if r["truth"]:
        hit = r["truth"] == r["agg_name"]
        st.markdown(
            f'<span class="pill {"ok" if hit else "warn"}">{"判对" if hit else "判错"}</span>'
            f'<span class="small">真实类别 <b>{CLASS_ZH.get(r["truth"], r["truth"])}</b>'
            f'（{r["truth"]}）</span>', unsafe_allow_html=True)

    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        names = r["desc"]["class_names"]
        probs = np.asarray(r["mean_prob"])
        order = np.argsort(probs)[::-1]
        fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
        ax.bar([CLASS_ZH.get(names[i], names[i]) for i in order], probs[order],
               color=[ORANGE if i == r["agg_name"] else BLUE for i in order])
        for i, v in enumerate(probs[order]):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_title("记录级平均概率", fontsize=11)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
        show_fig(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
        ax.plot(r["ent"], color=BLUE, lw=1.3, label="总不确定性 H")
        if r["alea"] is not None:
            ax.plot(np.ravel(r["alea"]), color=GREEN, lw=1, alpha=.85, label="偶然 U_A")
            ax.plot(np.ravel(r["epi"]), color=ORANGE, lw=1, alpha=.9, label="认知 U_E")
        ax.axhline(threshold, color=RED, ls="--", lw=1, label=f"τ={threshold:.2f}")
        ax.set_xlabel("窗口序号")
        ax.set_ylabel("不确定性")
        ax.legend(fontsize=8, ncol=2)
        ax.set_title("逐窗不确定性", fontsize=11)
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        show_fig(fig)

    st.markdown("**逐窗概率热力图**")
    names = r["desc"]["class_names"]
    fig, ax = plt.subplots(figsize=(10.5, 2.5), dpi=150)
    im = ax.imshow(np.asarray(r["probs"]).T, aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([CLASS_ZH.get(n, n) for n in names], fontsize=9)
    ax.set_xlabel("窗口序号", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=.03, pad=.02)
    show_fig(fig)

    payload = {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
               for k, v in r.items()}
    st.download_button("下载诊断结果 JSON",
                       json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name=f"diagnosis_{r['name']}.json", mime="application/json")

    st.markdown(
        '<div class="note warnbox"><b>这页展示什么</b>：单模型的不确定性分解与拒判链路，'
        '以及它为什么会把 broken 判成 wear（这正是报告里的类别坍缩）。'
        '<b>不展示什么</b>：最终系统是 021 的双分支 + 类条件路由，'
        '其权重未随仓库分发，因此这里用 M5 单模型做能力演示，不代表最终精度。</div>',
        unsafe_allow_html=True)


def page_agent_review(d: dict) -> None:
    st.markdown("# 智能体决策 · 实验回放")
    st.caption("Phase 2.5 已保存的记录级结果；这里不运行新模型，也不将研究结果称为实时部署。")
    out = ROOT / "phase2_5_hier_soip" / "outputs"
    audit_path = out / "e3_agent_interface_audit.csv"
    records_path = out / "e3_record_aggregation.csv"
    if not audit_path.exists() or not records_path.exists():
        st.info("尚未找到 Phase 2.5 的 E3 结果。完成 run_phase2_5.py 后可在此回放。")
        return

    audit = pd.read_csv(audit_path)
    records = pd.read_csv(records_path)
    split = st.selectbox("评估范围", ["test", "test_ood", "calib", "source_oof"],
                         format_func=lambda x: {"test": "Test · 工况2 25 Hz",
                                                "test_ood": "Test OOD · 工况2 30/35 Hz（探索性）",
                                                "calib": "校准集 · 工况2 20 Hz",
                                                "source_oof": "源域留一转速"}[x])
    row = audit.loc[audit["split"] == split].iloc[0]
    a, b, c, e = st.columns(4)
    a.metric("原始记录", int(row["n_files"]))
    b.metric("自动接受", f'{float(row["accept_final_rate"]):.0%}')
    c.metric("建议复测", f'{float(row["reassess_rate"]):.0%}')
    e.metric("人工审核", f'{float(row["human_review_rate"]):.0%}')
    st.caption("复测建议可能与最终接受/审核统计重叠；三项比例不应相加。"
               "阈值由源域与校准集确定，Test/OOD 标签仅用于评价。")

    view = records.loc[(records["split"] == split) &
                       (records["agg_method"] == "tail_risk_aware")].copy()
    view["真实类别"] = view["true_name"].map(CLASS_ZH)
    view["预测类别"] = view["pred_name"].map(CLASS_ZH)
    view["预测正确"] = view["rec_correct"].astype(bool)
    view = view.rename(columns={"file": "记录", "speed": "转速 Hz", "conf": "预测概率",
                                "R_acc_q90": "接受风险上界", "s_shift_q90": "偏移分位数",
                                "d_js_mean": "分支分歧"})
    st.markdown("### 逐记录证据")
    st.dataframe(view[["记录", "转速 Hz", "真实类别", "预测类别", "预测正确",
                       "预测概率", "接受风险上界", "偏移分位数", "分支分歧"]],
                 hide_index=True, width="stretch")
    st.caption("逐记录表展示已保存的尾部风险聚合证据；当前输出没有逐记录的最终动作标签，"
               "因此不从这些数值反推 ACCEPT / REASSESS / HUMAN_REVIEW。")


# --------------------------------------------------------------------------- #
# 6. 答辩问答
# --------------------------------------------------------------------------- #
def page_qa(d: dict) -> None:
    st.markdown("# 答辩问答")
    st.markdown('<div class="small">12 个预设问题，回答口径与汇报稿件一致；'
                '先看左边三列，再看逐题。</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**可以讲（带限定）**")
        for x in d.get("can_say", []):
            st.markdown(f"- {x}")
    with c2:
        st.markdown("**不能讲**")
        for x in d.get("cannot_say", []):
            st.markdown(f"- :red[{x}]")

    st.markdown("---")
    st.markdown("**数据协议与限制**")
    for x in d.get("limits", []):
        st.markdown(f"- {x}")

    st.markdown("---")
    st.markdown("### 逐题")
    for i, qa in enumerate(d.get("qa", []), 1):
        with st.expander(f"Q{i}. {qa['q']}"):
            st.markdown(qa["a"])


# --------------------------------------------------------------------------- #
def main() -> None:
    d = defense()
    if not d:
        st.error("缺少 showcase/data/defense.json，先运行 `python showcase/build_data.py`")

    with st.sidebar:
        st.markdown("## 🌬️ 风电齿轮箱诊断")
        st.caption("答辩展示 · 23 个阶段 · 40 条真实记录")
        page = st.radio("页面", ["一页纸", "研究路线", "核心结果", "系统架构",
                                 "在线诊断", "智能体决策", "答辩问答"], label_visibility="collapsed")
        st.divider()
        st.caption("数据：WT-Planetary 40 条\n"
                   "协议：工况1 训练 / 工况2 跨工况\n"
                   "单位：原始文件，窗口不独立")
        if st.button("重载数据", width="stretch"):
            load_json.clear()
            st.rerun()

    {"一页纸": page_cover, "研究路线": page_route, "核心结果": page_results,
     "系统架构": page_system, "在线诊断": page_demo,
     "智能体决策": page_agent_review, "答辩问答": page_qa}[page](d)


if __name__ == "__main__":
    main()

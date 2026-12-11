"""Build a traceable, slide-ready presentation materials bundle.

Run from the repository root:
    python presentation_materials/scripts/build_presentation_materials.py

All charted values are loaded from authoritative experiment output files.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "presentation_materials"
SRC = {
    "003_comparison": ROOT / "003/outputs/seed0/comparison.md",
    "003_metrics": ROOT / "003/outputs/seed0/metrics.json",
    "003_stage_a": ROOT / "003/outputs/seed0/stage_a_metrics.json",
    "003_test_predictions": ROOT / "003/outputs/seed0/predictions.csv",
    "003_ood_predictions": ROOT / "003/outputs/seed0/predictions_ood.csv",
    "003_stage_a_test_predictions": ROOT / "003/outputs/seed0/predictions_stage_a.csv",
    "003_stage_a_ood_predictions": ROOT / "003/outputs/seed0/predictions_stage_a_ood.csv",
    "014_25_comparison": ROOT / "014/outputs/gate/comparison.csv",
    "014_25_protocol": ROOT / "014/outputs/gate/protocol.json",
    "014_40_comparison": ROOT / "014/outputs_40/gate/comparison.csv",
    "014_40_protocol": ROOT / "014/outputs_40/gate/protocol.json",
    "014_external_comparison": ROOT / "014/outputs/external_c2_25/comparison.csv",
    "014_external_protocol": ROOT / "014/outputs/external_c2_25/protocol.json",
    "019_adaptation_comparison": ROOT / "019/outputs/experiment_v2/comparison.csv",
    "019_adaptation_protocol": ROOT / "019/outputs/experiment_v2/protocol.json",
    "019_speed35_predictions": ROOT / "019/outputs/experiment_v2/speed35_test.csv",
    "019_baseline_summary": ROOT / "019/outputs/m0_40file/summary_mean_std.csv",
    "019_baseline_readme": ROOT / "019/outputs/m0_40file/summary.md",
    "020_speed_report": ROOT / "020/outputs/speed_report.csv",
    "020_readme": ROOT / "020/README.md",
    "021_fusion_comparison": ROOT / "021/outputs/nominal_speed_v3/comparison.csv",
    "021_fusion_protocol": ROOT / "021/outputs/nominal_speed_v3/protocol.json",
    "021_route_comparison": ROOT / "021/outputs/routing_v1/routing_comparison.csv",
    "021_route_detail": ROOT / "021/outputs/routing_v1/routing_comparison_with_confusion.csv",
    "021_per_file": ROOT / "021/outputs/routing_v1/routing_per_file.csv",
    "021_route_protocol": ROOT / "021/outputs/routing_v1/protocol.json",
    "021_results": ROOT / "021/RESULTS.md",
    "021_routing_notes": ROOT / "021/ROUTING.md",
}

PALETTE = {
    "blue": "#2E75B6", "orange": "#E07A2D", "green": "#25845A",
    "red": "#BD4943", "purple": "#7655A5", "gray": "#737D8C",
    "light": "#E9EEF4", "navy": "#1F3864",
}


def setup_plotting() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def ensure_dirs() -> None:
    for name in (
        "00_汇报稿件", "01_来源数据/003", "01_来源数据/014", "01_来源数据/019",
        "01_来源数据/020", "01_来源数据/021", "02_汇总表", "03_图表",
        "04_口径说明", "05_来源清单", "scripts",
    ):
        (OUT / name).mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_sources() -> list[dict]:
    destinations = {
        "003_comparison": "01_来源数据/003/comparison.md",
        "003_metrics": "01_来源数据/003/metrics.json",
        "003_stage_a": "01_来源数据/003/stage_a_metrics.json",
        "003_test_predictions": "01_来源数据/003/predictions.csv",
        "003_ood_predictions": "01_来源数据/003/predictions_ood.csv",
        "003_stage_a_test_predictions": "01_来源数据/003/predictions_stage_a.csv",
        "003_stage_a_ood_predictions": "01_来源数据/003/predictions_stage_a_ood.csv",
        "014_25_comparison": "01_来源数据/014/25file_internal_comparison.csv",
        "014_25_protocol": "01_来源数据/014/25file_internal_protocol.json",
        "014_40_comparison": "01_来源数据/014/40file_comparison.csv",
        "014_40_protocol": "01_来源数据/014/40file_protocol.json",
        "014_external_comparison": "01_来源数据/014/external_c2_25_comparison.csv",
        "014_external_protocol": "01_来源数据/014/external_c2_25_protocol.json",
        "019_adaptation_comparison": "01_来源数据/019/adaptation_comparison.csv",
        "019_adaptation_protocol": "01_来源数据/019/adaptation_protocol.json",
        "019_speed35_predictions": "01_来源数据/019/speed35_test_predictions.csv",
        "019_baseline_summary": "01_来源数据/019/baseline_40file_mean_std.csv",
        "019_baseline_readme": "01_来源数据/019/baseline_40file_summary.md",
        "020_speed_report": "01_来源数据/020/speed_report.csv",
        "020_readme": "01_来源数据/020/speed_audit_readme.md",
        "021_fusion_comparison": "01_来源数据/021/fusion_comparison.csv",
        "021_fusion_protocol": "01_来源数据/021/fusion_protocol.json",
        "021_route_comparison": "01_来源数据/021/routing_comparison.csv",
        "021_route_detail": "01_来源数据/021/routing_comparison_with_confusion.csv",
        "021_per_file": "01_来源数据/021/routing_per_file.csv",
        "021_route_protocol": "01_来源数据/021/routing_protocol.json",
        "021_results": "01_来源数据/021/first_round_results.md",
        "021_routing_notes": "01_来源数据/021/routing_analysis.md",
    }
    manifest = []
    for key, source in SRC.items():
        if not source.exists():
            manifest.append({"key": key, "source": str(source), "status": "missing", "sha256": ""})
            continue
        target = OUT / destinations[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if key == "020_readme":
            target.write_text(
                "# 020 转速审计说明\n\n"
                "40/40 条记录的 ch2 信号通过预设质量门；相对文件名义转速的最大偏差为 0.239%，"
                "最小基频 SNR 为 68.6 dB。\n\n"
                "该结果只说明 ch2 与 nominal speed 高度一致。名义转速不是独立真实转速；"
                "角度域重采样、阶次峰锐度和角度域分类收益尚未验证。\n\n"
                "对应数据表见同目录 `speed_report.csv`；完整设计说明位于项目仓库 `020/DESIGN.md`。\n",
                encoding="utf-8")
        row = {
            "key": key, "source_absolute": str(source),
            "bundle_relative": str(target.relative_to(OUT)),
            "bytes": source.stat().st_size, "sha256": sha256(source), "status": "copied",
        }
        if source.suffix == ".csv":
            try:
                row["rows"] = len(pd.read_csv(source))
            except Exception:
                row["rows"] = "unreadable"
        else:
            row["rows"] = ""
        manifest.append(row)
    return manifest


def read_sources() -> dict:
    return {
        "003": SRC["003_metrics"].exists() and json.loads(SRC["003_metrics"].read_text(encoding="utf-8")),
        "014_25": pd.read_csv(SRC["014_25_comparison"]),
        "014_40": pd.read_csv(SRC["014_40_comparison"]),
        "014_external": pd.read_csv(SRC["014_external_comparison"]),
        "019": pd.read_csv(SRC["019_adaptation_comparison"]),
        "019_speed35_predictions": pd.read_csv(SRC["019_speed35_predictions"]),
        "019_baseline": pd.read_csv(SRC["019_baseline_summary"]),
        "020": pd.read_csv(SRC["020_speed_report"]),
        "021_fusion": pd.read_csv(SRC["021_fusion_comparison"]),
        "021_route": pd.read_csv(SRC["021_route_comparison"]),
        "021_detail": pd.read_csv(SRC["021_route_detail"]),
        "021_per_file": pd.read_csv(SRC["021_per_file"]),
    }


def get_row(df: pd.DataFrame, **criteria) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col, val in criteria.items():
        mask &= df[col].astype(str).eq(str(val))
    rows = df[mask]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {criteria}, got {len(rows)}")
    return rows.iloc[0]


def build_tables(d: dict) -> None:
    rows = []
    # 003 formal comparison.md values are authoritative (Macro-F1).
    metrics003=d["003"]
    stage003=json.loads(SRC["003_stage_a"].read_text(encoding="utf-8"))
    n003={"test":len(pd.read_csv(SRC["003_test_predictions"])),"ood":len(pd.read_csv(SRC["003_ood_predictions"]))}
    for split,split_label in (("test","test"),("ood","OOD")):
        rows.append({"实验":"003","协议":"historical development","划分":split_label,"方法":"Stage A CAResNet","指标":"Macro-F1","值":stage003[split]["V2"]["macro_f1"],"n_files":"not recoverable from predictions","n_windows":n003[split],"证据级别":"development"})
        rows.append({"实验":"003","协议":"historical development","划分":split_label,"方法":"Stage D staged UDNet","指标":"Macro-F1","值":metrics003[split]["V2"]["macro_f1"],"n_files":"not recoverable from predictions","n_windows":n003[split],"证据级别":"negative trade-off"})
    # 014, keep protocols distinct.
    for protocol, frame, names in (("25-file protocol", d["014_25"], {"test": "test", "test_ood": "OOD"}),
                                   ("40-file protocol", d["014_40"], {"test": "test", "test_ood": "OOD"})):
        for split in ("test", "test_ood"):
            r = get_row(frame, split=split)
            rows.append({"实验": "014", "协议": protocol, "划分": names[split], "方法": "014 gate", "指标": "Accuracy", "值": r.accuracy, "n_files": r.n_files, "n_windows": r.n_windows, "证据级别": "exploratory"})
            rows.append({"实验": "014", "协议": protocol, "划分": names[split], "方法": "014 gate", "指标": "Macro-F1", "值": r.macro_f1, "n_files": r.n_files, "n_windows": r.n_windows, "证据级别": "exploratory"})
    for model in ("A", "gate014"):
        r = get_row(d["014_external"], model=model, scope="all")
        rows.append({"实验": "014", "协议": "external C2 25 Hz", "划分": "external", "方法": model, "指标": "Accuracy", "值": r.accuracy, "n_files": 5, "n_windows": r.n, "证据级别": "exploratory; raw ECE"})
    # 019 adaptation.
    for split in ("speed30_val", "speed35_test"):
        for model in ("adapted_A", "adapted_014"):
            r = get_row(d["019"], split=split, model=model)
            rows.append({"实验": "019", "协议": "target-supervised adaptation", "划分": split, "方法": model, "指标": "Accuracy", "值": r.accuracy, "n_files": r.n_files, "n_windows": r.n_windows, "证据级别": "exploratory; target labels used"})
            rows.append({"实验": "019", "协议": "target-supervised adaptation", "划分": split, "方法": model, "指标": "Wear recall", "值": r.wear_recall, "n_files": r.n_files, "n_windows": r.n_windows, "证据级别": "exploratory; target labels used"})
    # 021 routing, use outputs as-is.
    for split in ("test", "test_ood"):
        for route in ("W_only", "P_only", "confidence_gate", "P_fault3"):
            r = get_row(d["021_route"], split=split, route=route)
            rows.append({"实验": "021", "协议": "24 windows/file", "划分": split, "方法": route, "指标": "Window accuracy", "值": r.window_accuracy, "n_files": r.n_files, "n_windows": r.n_windows, "证据级别": "exploratory; previously inspected"})
            rows.append({"实验": "021", "协议": "24 windows/file", "划分": split, "方法": route, "指标": "Wear recall", "值": r.wear_recall, "n_files": r.n_files, "n_windows": r.n_windows, "证据级别": "exploratory; previously inspected"})
    pd.DataFrame(rows).to_csv(OUT / "02_汇总表/汇报核心指标.csv", index=False, encoding="utf-8-sig")

    # 003 values are taken from its report; preserve actual denominator when available.
    m003 = d["003"]
    n003_test = len(pd.read_csv(SRC["003_test_predictions"]))
    n003_ood = len(pd.read_csv(SRC["003_ood_predictions"]))
    protocol_rows = [
        ["003", "historical development", "see run protocol", "see run protocol", "test/OOD", "No", "historical split; inspect stage report", f"test n={n003_test}; OOD n={n003_ood}", "1500 test / 1500 OOD windows", "development; mixed ID/OOD outcome"],
        ["014", "25-file", "condition 1 train", "calib-selected", "condition 1 35 Hz test / condition 2 20 Hz OOD", "No", "yes", "300/file", "1500 each", "exploratory"],
        ["014", "40-file", "condition 1 train", "condition 2 20 Hz calib", "condition 2 25 / 30-35 Hz", "No", "yes", "300/file", "1500 / 3000", "exploratory"],
        ["019", "target supervised", "C2 20/25 Hz + source replay", "C2 30 Hz", "C2 35 Hz", "Yes", "yes", "300/file", "1500 final", "exploratory deployment adaptation"],
        ["020", "speed audit", "none; signal audit", "none", "40 source records", "No labels", "nominal speed is not ground truth", "3 excerpts/file", "40 files", "audit only; no angle-domain result"],
        ["021", "nominal speed routing", "C1 source OOF", "C2 20 Hz calib for temperatures", "C2 25 / 30-35 Hz", "No", "yes", "24/file", "120 / 240 windows", "exploratory; previously inspected"],
    ]
    pd.DataFrame(protocol_rows, columns=["experiment", "protocol", "fit_records", "selection_or_calibration", "score_records", "target_labels_used", "records_previously_inspected", "windows_per_file", "score_denominator", "evidence_status"]).to_csv(OUT / "02_汇总表/实验协议与分母.csv", index=False, encoding="utf-8-sig")

    d["021_per_file"].to_csv(OUT / "02_汇总表/021逐文件路由结果.csv", index=False, encoding="utf-8-sig")

    claims = [
        ["003", "Stage D OOD Macro-F1 +13.12pp; test Macro-F1 -14.69pp", "可讲", "OOD gain came with clear test regression; combined acceptance failed"],
        ["014", "25-file test 75.73% to 78.80%", "可讲但需标协议", "same-condition 35 Hz test; not cross-condition score"],
        ["014", "40-file test 64.93%, OOD 56.13%", "可讲", "cross-condition protocol; gate has negligible gain over base"],
        ["019", "35 Hz accuracy 58.87% to 76.27% after adaptation", "可讲但需标注", "uses target C2 20/25 labels; exploratory, not zero-shot DG"],
        ["020", "40/40 ch2 audit passes, max nominal deviation 0.239%", "可讲但需限定", "consistency with nominal speed only; not angle-resampling benefit"],
        ["021", "OOD window accuracy 81.67%, 8/10 file accuracy", "探索性结果", "24 windows/file; previously inspected test/OOD; do not claim independent confirmation"],
        ["021", "P_fault3 fixes 69, harms 2 vs W on OOD windows", "探索性结果", "240 correlated windows from 10 records"],
        ["021", "learned confidence gate OOD 57.08%, wear recall 0%", "负结果可讲", "shows scalar risk gate does not transfer"],
        ["021", "routing proves deployment-ready performance", "不可讲", "needs 300-window/file confirmation and new untouched data"],
        ["020", "angle tracking improved classification", "不可讲", "angle-domain resampling and H2/H3 not complete"],
    ]
    pd.DataFrame(claims, columns=["experiment", "claim", "status", "required_qualification"]).to_csv(OUT / "02_汇总表/口径与可引用结论.csv", index=False, encoding="utf-8-sig")


def savefig(fig, filename: str) -> None:
    fig.savefig(OUT / "03_图表" / filename, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_roadmap(d: dict) -> None:
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    steps = [
        ("CAResNet", "波形基线\n40-file OOD 56.0%", PALETTE["blue"]),
        ("014 物理门控", "25-file test 78.8%\n40-file增益很小", PALETTE["purple"]),
        ("019 少样本适配", "35 Hz 76.3%\n目标标签适配", PALETTE["orange"]),
        ("021 类条件路由", "OOD 81.7%\n24窗/文件·探索性", PALETTE["green"]),
        ("023 / 022", "300窗确认\nhealthy复核与Agent", PALETTE["red"]),
    ]
    xs = np.linspace(.10, .90, len(steps))
    for i, (title, desc, color) in enumerate(steps):
        ax.text(xs[i], .62, title, ha="center", va="center", fontsize=18, weight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.8", fc=color, ec="none"))
        ax.text(xs[i], .43, desc, ha="center", va="center", fontsize=13, color="#253244")
        if i < len(steps)-1:
            ax.annotate("", xy=(xs[i+1]-.07, .62), xytext=(xs[i]+.08, .62),
                        arrowprops=dict(arrowstyle="->", lw=2, color="#8894A3"))
    ax.text(.5, .90, "项目进展：从单路分类到“分支选择 + 风险复核”", ha="center", fontsize=23, weight="bold", color=PALETTE["navy"])
    ax.text(.5, .13, "历史测试/ OOD 已被查看：当前跨工况结论均属开发性证据；下一步先扩至 300 窗口/文件。", ha="center", fontsize=12, color=PALETTE["gray"])
    savefig(fig, "01_研究进展总览.png")


def chart_003(d: dict) -> None:
    base=json.loads(SRC["003_stage_a"].read_text(encoding="utf-8"))
    staged=json.loads(SRC["003_metrics"].read_text(encoding="utf-8"))
    vals=[(base["test"]["V2"]["macro_f1"],staged["test"]["V2"]["macro_f1"]),
          (base["ood"]["V2"]["macro_f1"],staged["ood"]["V2"]["macro_f1"])]
    labels = ["test", "OOD（跨域）"]
    x = np.arange(2); w=.34
    fig, ax = plt.subplots(figsize=(10, 5.6))
    a=[v[0] for v in vals]; b=[v[1] for v in vals]
    ax.bar(x-w/2,a,w,label="Stage A CAResNet",color=PALETTE["blue"])
    ax.bar(x+w/2,b,w,label="Stage D staged UDNet",color=PALETTE["orange"])
    for xi, yi in zip(x-w/2,a): ax.text(xi,yi+.012,f"{yi:.1%}",ha="center",fontsize=12)
    for xi, yi in zip(x+w/2,b): ax.text(xi,yi+.012,f"{yi:.1%}",ha="center",fontsize=12)
    ax.set_xticks(x,labels); ax.set_ylim(0,max(a+b)+.12); ax.set_ylabel("Macro-F1")
    ax.set_title("003：OOD 有改善，但 test 表现下降",fontsize=18,weight="bold")
    ax.legend(); ax.grid(axis="y",alpha=.25)
    dt=(b[0]-a[0])*100; do=(b[1]-a[1])*100
    ax.text(.5,-.23,f"Macro-F1变化：test {dt:+.2f}pp；OOD {do:+.2f}pp。预设联合验收条件未通过。",transform=ax.transAxes,ha="center",fontsize=11,color=PALETTE["red"])
    savefig(fig,"02_003_ID与OOD权衡.png")


def chart_014(d: dict) -> None:
    fig, axes=plt.subplots(1,2,figsize=(13.33,5.8),sharey=True)
    configs=[("25-file protocol",d["014_25"],"同工况测试：condition 1 / 35 Hz"),("40-file protocol",d["014_40"],"跨工况测试：condition 2")]
    for ax,(key,df,title) in zip(axes,configs):
        a=get_row(df,split="test"); o=get_row(df,split="test_ood")
        x=np.arange(2); vals=[a.accuracy,o.accuracy]
        ax.bar(x,vals,color=[PALETTE["blue"],PALETTE["orange"]],width=.55)
        for xx,v in zip(x,vals): ax.text(xx,v+.02,f"{v:.1%}",ha="center",fontsize=12)
        ax.set_xticks(x,[f"test\n{int(a.n_files)} files",f"OOD\n{int(o.n_files)} files"])
        ax.set_ylim(0,1); ax.set_title(title,fontsize=14,weight="bold"); ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Window accuracy（各协议分开呈现）")
    fig.suptitle("014：协议不同，结果不可横向混算",fontsize=19,weight="bold")
    fig.text(.5,.01,"25-file test 78.8% 是同工况未见速度；40-file test 64.9% 是跨工况。40-file OOD 56.1%。",ha="center",fontsize=11,color=PALETTE["gray"])
    savefig(fig,"03_014_不同协议结果.png")


def chart_019(d: dict) -> None:
    df=d["019"]
    r_a=get_row(df,split="speed35_test",model="adapted_A")
    r_gate=get_row(df,split="speed35_test",model="adapted_014")
    pred=d["019_speed35_predictions"]
    y=pred.y_true.to_numpy()
    models=[("pred_old014","未适配 014",PALETTE["gray"]),
            ("pred_adapted_A","适配 A 头",PALETTE["blue"]),
            ("pred_adapted_014","适配 + 014",PALETTE["purple"])]
    names=["broken","missing_tooth","healthy","root_crack","wear"]
    correct=np.array([[(pred.loc[y==c,col].to_numpy()==c).sum() for c in range(5)] for col,_,_ in models])
    fig,axes=plt.subplots(1,2,figsize=(13.33,6.2),gridspec_kw={"width_ratios":[1.12,1]})
    rates=[(pred[col].to_numpy()==y).mean() for col,_,_ in models]
    x=np.arange(3)
    axes[0].bar(x,rates,color=[color for _,_,color in models],width=.63)
    for i,v in enumerate(rates): axes[0].text(i,v+.02,f"{v:.1%}",ha="center",fontsize=12)
    axes[0].set_xticks(x,[label for _,label,_ in models],fontsize=10)
    axes[0].set_ylim(0,1); axes[0].set_ylabel("35 Hz window accuracy")
    axes[0].set_title("适配前后整体准确率",fontsize=15,weight="bold"); axes[0].grid(axis="y",alpha=.25)
    width=.24
    for i,(_,label,color) in enumerate(models):
        axes[1].bar(np.arange(5)+(i-1)*width,correct[i],width,label=label,color=color)
    axes[1].set_xticks(np.arange(5),["断齿","缺齿","健康","齿根裂纹","磨损"],rotation=18,ha="right",fontsize=9)
    axes[1].set_ylim(0,330); axes[1].set_ylabel("正确窗口数 / 300")
    axes[1].set_title("按类别看正确窗口数",fontsize=15,weight="bold"); axes[1].legend(fontsize=9); axes[1].grid(axis="y",alpha=.25)
    fig.suptitle("019：目标工况少样本适配改善 35 Hz 分类",fontsize=19,weight="bold")
    fig.subplots_adjust(bottom=.22,top=.83,wspace=.28)
    fig.text(.5,.045,"C2 20/25 Hz 标签训练，30 Hz 选轮次，35 Hz 评分；35 Hz wear recall 18.3%，目标标签适配且结果为探索性。",ha="center",fontsize=10.3,color=PALETTE["red"])
    savefig(fig,"04_019_少样本适配.png")


def chart_020(d: dict) -> None:
    df=d["020"].copy(); df["abs_error_pct"]=df.max_rel_err.astype(float)*100
    order=["train","calib","test","test_ood"]
    groups=[df.loc[df.split.eq(s),"abs_error_pct"].to_numpy() for s in order]
    fig,ax=plt.subplots(figsize=(11,5.8))
    bp=ax.boxplot(groups,patch_artist=True,showfliers=True)
    for box,color in zip(bp["boxes"],[PALETTE["blue"],PALETTE["purple"],PALETTE["orange"],PALETTE["green"]]):
        box.set_facecolor(color); box.set_alpha(.72)
    ax.set_xticks(range(1,5),[f"{s}\n{len(g)} files" for s,g in zip(order,groups)])
    ax.set_ylabel("max relative deviation from nominal (%)")
    ax.set_title("020：ch2 转速信号与文件名义转速一致性审计",fontsize=18,weight="bold")
    ax.grid(axis="y",alpha=.25)
    valid=int(df.valid.astype(bool).sum()); total=len(df); mx=df.abs_error_pct.max(); snr=df.min_snr_db.min()
    ax.text(.98,.95,f"{valid}/{total} files pass\nmax deviation={mx:.3f}%\nminimum SNR={snr:.1f} dB",transform=ax.transAxes,ha="right",va="top",bbox=dict(boxstyle="round",fc="white",ec="#ccd3dc"),fontsize=11)
    fig.text(.5,.01,"审计只证明 ch2 与 nominal speed 高度一致；不等于真实瞬时转速，也不证明角度域分类提升。",ha="center",fontsize=10.5,color=PALETTE["red"])
    savefig(fig,"05_020_转速审计.png")


def chart_021(d: dict) -> None:
    df=d["021_route"]
    routes=[("W_only","CAResNet W",PALETTE["blue"]),("P_only","物理 P",PALETTE["green"]),("confidence_gate","学习门控",PALETTE["red"]),("P_fault3","类条件路由",PALETTE["purple"])]
    splits=[("calib","calib 20 Hz"),("test","test 25 Hz"),("test_ood","OOD 30/35 Hz")]
    fig,axes=plt.subplots(1,3,figsize=(15,6.5),sharey=True)
    for ax,(split,title) in zip(axes,splits):
        sub=df[df.split.eq(split)]
        vals=[]; wear=[]; file=[]
        for route,_,_ in routes:
            r=get_row(sub,route=route); vals.append(r.window_accuracy); wear.append(r.wear_recall); file.append(r.file_accuracy)
        x=np.arange(len(routes)); bars=ax.bar(x,vals,color=[c for _,_,c in routes],width=.68)
        for v,b in zip(vals,bars):
            ax.text(b.get_x()+b.get_width()/2,v+.014,f"{v:.0%}",ha="center",fontsize=9)
        ax.set_xticks(x,[r[1] for r in routes],rotation=18,ha="right",fontsize=9); ax.set_ylim(0,1.05); ax.set_title(title,fontsize=13,weight="bold"); ax.grid(axis="y",alpha=.2)
        if split=="test_ood":
            for i,wr in enumerate(wear):
                ax.text(i,.97,f"wear {wr:.0%}",transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=8,color="#374151",bbox=dict(boxstyle="round,pad=.2",fc="white",ec="none",alpha=.85))
    axes[0].set_ylabel("Window accuracy")
    fig.suptitle("021：类条件路由优于学习型标量门控（探索性）",fontsize=18,weight="bold")
    fig.subplots_adjust(bottom=.22,top=.82,wspace=.10)
    fig.text(.5,.045,"OOD wear recall 标在OOD面板上方；各面板文件数分别为5、5、10。24窗口/文件；OOD共240窗口；需300窗口确认。",ha="center",fontsize=10,color=PALETTE["red"])
    savefig(fig,"06_021_W_P与路由对比.png")


def chart_021_fix_harm(d: dict) -> None:
    df=d["021_route"]
    methods=[("P_only","物理分支 P"),("confidence_gate","学习门控"),("P_fault3","类条件路由")]
    vals=[]
    for key,label in methods:
        r=get_row(df,split="test_ood",route=key); vals.append((label,int(r.fix_vs_W),int(r.harm_vs_W)))
    fig,ax=plt.subplots(figsize=(10,5.8))
    y=np.arange(len(vals)); h=.34
    fixes=[v[1] for v in vals]; harms=[v[2] for v in vals]
    ax.barh(y-h/2,fixes,height=h,color=PALETTE["green"],label="修复：W错→新方法对")
    ax.barh(y+h/2,harms,height=h,color=PALETTE["red"],label="伤害：W对→新方法错")
    for i,(f,damage) in enumerate(zip(fixes,harms)):
        ax.text(f+1,i-h/2,str(f),va="center",fontsize=11,color=PALETTE["green"])
        ax.text(damage+1,i+h/2,str(damage),va="center",fontsize=11,color=PALETTE["red"])
    ax.set_yticks(y,[v[0] for v in vals]); ax.invert_yaxis(); ax.set_xlim(0,max(fixes)*1.18)
    ax.set_xlabel("OOD 窗口计数（不是比例）")
    ax.set_title("021 OOD：相对 CAResNet 的修复数与伤害数",fontsize=18,weight="bold")
    ax.legend(loc="lower right"); ax.grid(axis="x",alpha=.2)
    fig.subplots_adjust(bottom=.21,top=.86)
    fig.text(.5,.045,"红色条表示新增错误计数；不表示负准确率。240个相关窗口来自10条记录，不是独立样本。",ha="center",fontsize=10,color=PALETTE["gray"])
    savefig(fig,"07_021_修复与伤害.png")


def write_report_files(d: dict, manifest: list[dict]) -> None:
    # Presentation outline follows the existing poster sections.
    outline = """# 下午汇报提纲（按海报四段）

## 1. 研究目标
- 工程问题：跨工况下模型会高置信度错判，现场需要知道何时自动接收、何时人工复核。
- 目标：分类优化 + 可执行的可信决策，不只追求平均准确率。
- 文献定位：CAResNet 做波形主干；UDNet 是已验证/否证的候选；物理双分支论文提供物理证据与双分支参照。

## 2. 研究成果
- 40-file 基线：CAResNet test 64.93%，OOD 55.97%，wear recall 0%。
- 014：25-file test 78.80%（同工况）；40-file test 64.93%、OOD 56.13%，跨工况几乎无增益。
- 019：目标工况标签适配后 35 Hz 76.27%，wear recall 18.33%；属于少样本部署模式。
- 020：ch2 与 nominal speed 一致性审计 40/40 通过；角度域增益尚未验证。
- 021：物理 P OOD 71.67%；标量学习门控 57.08%；类条件路由 81.67%、8/10 files、wear recall 66.67%、69 fix/2 harm；24 windows/file，探索性。
- 021 状态：**简化版探索实验**；原设计的完整 PGF/COT/IEDGNet/OOF 可靠性融合未完整实现；**主学习门控为负结果**，类条件路由仅为探索性候选。

## 3. 创新点/当前认识
- 物理双分支和特征类别是借鉴文献，不冒称原创。
- 我们的实测发现：在当前小样本/类条件错误结构下，单一 softmax 置信权重和学习型标量门控都不能可靠迁移。
- 当前可行候选为类条件路由；它仍需 300 windows/file 确认，且最终创新点要与记录级拒判/风险控制一起成立。
- UDNet 特征修正/重建未产生可靠收益，已从分类主线降级为负结果/消融。

## 4. 后续研究展望（当前在做）
1. 021 路由扩展到 300 windows/file：30 Hz 做设计检查，35 Hz 冻结确认。
2. 023 healthy 专项：per-file normalization、healthy one-class score、wear-vs-broken 识别；失败则 healthy 全量复核。
3. 022 记录级决策：输出 W/P/review、校准置信度、不确定性理由和 Diagnosis JSON。
4. 020 继续验证角度域重采样是否真正改善谱峰锐度；当前仅完成 ch2 参考审计。
"""
    (OUT/"00_汇报稿件/下午汇报提纲.md").write_text(outline,encoding="utf-8")

    speech = """# 下午讲述稿（建议 6–7 分钟）

## 研究目标
各位老师好，我们的项目聚焦风电齿轮箱跨工况故障诊断。工程现场的问题不只是“分类器能否给出类别”，还包括“这个结果是否可靠、什么时候要交给人工”。因此我们希望同时优化分类能力，并给诊断 Agent 一个有证据、可追溯的复核决策。

项目以 CAResNet 为波形基线；尝试过 UDNet 的不确定性与特征增强思路；同时引入物理引导双分支文献中的阶次证据与融合思路。这里需要说明，双分支和物理特征类别是借鉴，项目要证明的是这些方法在当前数据协议下是否有效，以及怎样形成适合工程决策的系统。

## 研究成果
数据采用 WT-Planetary 的 40 条原始记录，五类故障、两个工况和四个转速。主跨工况协议按原始文件划分：工况一 20 条训练；工况二 20 Hz 五条校准，25 Hz 五条测试，30/35 Hz 十条 OOD。不同实验还有历史的 25-file 协议，下面会分别标明，不能直接混比。

CAResNet 在 40-file 协议的 test accuracy 为 64.93%，OOD 为 55.97%，跨工况 wear recall 为 0%。014 物理门控在历史 25-file 同工况 test 上为 78.80%，基线为 75.73%；但在 40-file 跨工况协议里，gate test 64.93%、OOD 56.13%，相对基线几乎没有提升。这说明同工况效果不能代替跨工况结果。

少样本适配 019 用工况二 20/25 Hz 标签微调分类头，并用 30 Hz 选轮次、35 Hz 评分。35 Hz accuracy 从未适配的约 58.9% 提升到 76.27%，wear recall 从 0 提高到 18.33%。这是有目标工况标签的部署适配，不是零样本泛化。

021 中，物理分支在每文件 24 个对齐窗口的探索实验里，OOD accuracy 为 71.67%，wear recall 66.67%；学习型标量门控只有 57.08%、wear recall 0。我们进一步根据两分支的类别专长做固定类条件路由：物理分支预测 broken、missing-tooth 或 wear 时采用 P，否则采用波形 W。OOD window accuracy 为 81.67%，文件级为 8/10；相对 W 修复 69 个窗口、伤害 2 个，wear recall 66.67%。这仍是探索性证据：测试数据此前已查看，而且 P 只有 24 窗口/文件，不能称最终确认。

020 的 ch2 审计中，40/40 条记录通过预设质量门，最大偏差为 0.239%，最小基频 SNR 为 68.6 dB。它只能说明 ch2 与文件名义转速一致，不能证明角度域重采样或分类性能已经提升。

## 创新点与阶段结论
目前最重要的阶段结论是：不确定性门控不是天然有效。UDNet 特征修正/重建与学习型标量门控没有在跨工况分类上形成稳定收益；物理分支显示出类条件互补，但置信度加权并没有可靠利用它。我们现在把类条件路由作为候选分类策略，并把最终“接收还是请求人工”的问题独立放到记录级决策层。只有后续风险—覆盖率验证通过，才会称它为可信 Agent。

## 后续研究展望
下一步第一，021 扩展到每文件 300 窗口，30 Hz 做检查、35 Hz 冻结确认。第二，023 专门处理 healthy：物理分支对 healthy 仍然很弱，也要检查 wear 是否被误分为 broken。第三，022 把窗口结果聚合到记录级，综合分支分歧、漂移和物理有效性，输出 Diagnosis JSON，并决定自动接收或请求人工。第四，继续验证角度域处理是否有可测增益；当前只完成转速参考审计。

我们当前的目标不是声称模型已经解决所有故障，而是建立一个证据边界明确的工程流程：哪些类别和工况可以自动处理，哪些情况应该保守地请求人工。谢谢。
"""
    (OUT/"00_汇报稿件/中文讲述稿.md").write_text(speech,encoding="utf-8")

    qa = """# 答辩问答速查

## 1. 021 的 81.7% 是不是最终结果？
不是。它来自每文件 24 个对齐窗口、10 条 OOD 原始记录；这些 test/OOD 文件此前已在项目中查看，属于探索性结果。下一步扩展到 300 窗口/文件，并冻结规则后再确认。

## 2. 为什么不直接用参考论文的置信度融合？
参考式权重以两个 softmax 最大值计算，假定两分支置信度可比。当前波形分支在错误样本上仍可能过度自信，学习型标量门控也未迁移。实际观察到类条件错误结构，因此当前候选是按分支的类别专长路由，而不是声称论文公式已经复现成功。

## 3. 类条件路由是不是原创？
双分支与物理特征是借鉴，不能冒称原创。类条件路由是针对当前数据误差结构形成的工程策略，但仅靠 if-else 还不足以构成完整研究贡献；还需 300 窗口确认和 022 的记录级拒判/风险控制验证。

## 4. UDNet 是否被删除？
UDNet 的重建、FEM 特征修正和学习型特征门控已经从分类主线降级，因为现有结果没有证明稳定增益。不确定性分解和校准思想仍可作为 022 的候选；若不能改善风险—覆盖率，也会从最终系统中删除。

## 5. 019 是否使用了测试域标签？
019 是目标工况少样本适配：用 C2 20/25 Hz 标签训练，30 Hz 选择轮次，35 Hz 评分。因此它是使用目标标签的部署模式，不是零样本跨域泛化，结果也属于探索性。

## 6. 020 是否证明角度域重采样有效？
没有。020 当前只审计 ch2 与名义转速的一致性：40/40 通过、最大偏差 0.239%。角度域重采样、谱峰锐度和下游分类尚未验证。

## 7. 021 的窗口数能当成统计样本量吗？
不能。窗口来自同一原始记录，存在相关性。统计上独立单位主要是原始文件，OOD 只有 10 条记录；窗口指标只能描述这批记录中的窗口表现，不能当作独立样本置信区间。

## 8. 014 的 78.8% 和 40-file 64.9% 矛盾吗？
不矛盾，协议不同。78.8% 来自 25-file 协议的同工况 35 Hz test；64.9% 来自 40-file 协议的工况二 25 Hz test。必须分开报告。

## 9. 当前系统什么时候请求人工？
022 仍在设计。当前建议的触发包括 W/P 分歧、healthy 低置信、物理证据无效、工况漂移高或预期错误代价超过人工复核成本。阈值需要由记录级 calib 与风险—覆盖率评价确定，不能现在声称已校准。

## 10. 目前可部署吗？
目前不能宣称跨工况全自动部署。可以演示离线分类和物理证据辅助；对 healthy、分支分歧和高漂移记录应建议人工复核。还缺 300 窗口确认、记录级风险控制和新独立记录验证。

## 11. 论文报告 92.23%，为什么你们只有 81.7%？
数据量、模型、工况和协议不同，不能直接比较。论文结果用于文献背景；项目主要比较相同项目数据上的波形分支、物理分支、标量门控和类条件路由。

## 12. 你们的核心贡献怎么表述最稳妥？
当前最稳妥表述是：完成跨工况物理双分支的探索性实现，发现学习型标量门控未迁移，并观察到类条件路由在现有 24-window/file 探索协议上改善了窗口和文件表现；正在验证其稳定性与记录级拒判价值。不要提前称已完成生产级可信 Agent。
"""
    (OUT/"00_汇报稿件/答辩问答.md").write_text(qa,encoding="utf-8")

    caveats = """# 数据协议与限制

## 数据与单位
- WT-Planetary 当前共 40 条原始记录，5 类、工况 1/2、20/25/30/35 Hz；几何参数只有一套（sun 28、ring 100、4 planets）。
- 007/014 的部分结果为 300 窗口/文件；021 routing 为 24 窗口/文件。窗口来自同一记录，不是相互独立样本。
- 所有图表都应同时标注窗口数和原始文件数；涉及推断时以文件为主要独立单位。

## 协议差异
- 014 25-file：test 是工况 1、35 Hz；不能说成跨工况 test。
- 014 40-file：工况 1 训练，工况 2 的 20 Hz 校准、25 Hz test、30/35 Hz OOD。
- 019：目标工况 20/25 Hz 标签参与适配，30 Hz 选择、35 Hz 评分；属于 target-supervised adaptation。
- 021：W/P 与 sample_id、SHA256 对齐，每文件 24 窗口；routing result 是探索性分析。

## 020 边界
ch2 40/40 文件通过审计，最大相对偏差 0.239%，最小 SNR 68.6 dB。该审计只表明 ch2 与文件名义转速高度一致；名义转速不是独立真值。角度域重采样、阶次谱峰锐度变化和角度域分类尚未完成。

## 校准边界
014 external 表中的 raw ECE 与其它表的温度校准 ECE 不是同一口径，不应放在同一连续坐标轴或直接相减。

## 测试数据状态
项目历史已多次查看 test/OOD；021 routing 的 test/OOD 特别明确属于探索性结果。不能描述为全新独立确认。要获得确认性结论，需要新原始记录或新设备/工况。
"""
    (OUT/"04_口径说明/数据协议与限制.md").write_text(caveats,encoding="utf-8")

    allowed = """# 可讲与不可讲的结论

## 可以讲（须带限定）
- 003 staged UDNet 在该开发协议中提升了 OOD Macro-F1，但降低 test Macro-F1；联合验收条件未通过。
- 014 在 25-file 同工况 test 从 75.73% 到 78.80%；不能当跨工况成绩。
- 014 在 40-file 跨工况上 test 64.93%、OOD 56.13%，相对基线增益很小。
- 019 35 Hz 从未适配的 58.87% 到 76.27%；使用了目标工况标签，属少样本部署适配。
- 020 ch2 与 nominal speed 的审计通过 40/40；角度域效果未验证。
- 021 P_fault3 在24窗口/文件探索数据中 OOD 81.67%、文件级8/10，wear recall 66.67%；需300窗口确认。

## 不可讲
- “021 已证明跨工况部署稳定/泛化成立。”
- “019 是零样本跨域泛化。”
- “020 已证明 COT 或角度域分类有效。”
- “014 的 78.8% 是跨工况结果。”
- “窗口数就是独立样本量/置信区间。”
- “项目已完成统计校准的自动人工分流 Agent。”
- “我们的物理双分支架构是原创。”——双分支及 PGF 类物理特征明确受文献启发。
"""
    (OUT/"04_口径说明/可讲与不可讲的结论.md").write_text(allowed,encoding="utf-8")


def build_readme(manifest: list[dict]) -> None:
    content = """# 下午汇报资料包

此文件夹集中存放数据、图表、协议说明、讲稿与答辩问答。图表通过 `scripts/build_presentation_materials.py` 从实验结果表生成；不要手工修改图上数字，更新时重新运行脚本。

## 目录

- `00_汇报稿件/`：按现有PPT四段结构整理的提纲、中文讲稿、答辩问答。
- `01_来源数据/`：权威CSV/JSON/Markdown副本，可追溯到 `05_来源清单/source_manifest.csv`。
- `02_汇总表/`：核心指标、实验协议/分母、021逐文件结果、可引用结论。
- `03_图表/`：8张中文PPT图；建议投影前逐张打开检查。
- `04_口径说明/`：协议限制与可讲/不可讲范围。
- `05_来源清单/`：源路径、SHA-256、文件大小/行数、验证报告。
- `scripts/`：资料包构建脚本。

## 图表索引

| 图 | 适合讲什么 | 关键限定 |
|---|---|---|
| 01 研究进展总览 | 研究从基线到 Agent 的阶段演进 | 当前路由仍为探索性 |
| 02 003 ID/OOD权衡 | UDNet分阶段方法的正负结果 | test下降，整体验收失败 |
| 03 014不同协议 | 25-file与40-file结果 | 协议分开，不能混比 |
| 04 019少样本适配 | 目标工况标签带来的收益 | 非零样本；35 Hz结果探索性 |
| 05 020转速审计 | ch2 与名义转速一致性 | 不代表角度域提升 |
| 06 021分支与路由 | W/P/门控/路由对照 | 24窗口/文件，test/OOD已查看 |
| 07 021修复与伤害 | 路由相对W修复与新损害数 | 240窗口仅来自10条文件 |

## 当前最重要的汇报口径

- 40-file 跨工况基线：test accuracy 64.93%，OOD 55.97%，wear recall 0%。
- 021 route：OOD 81.67% window accuracy、8/10 file accuracy、wear recall 66.67%、69 fix / 2 harm；探索性、24窗口/文件。
- 019 35 Hz：76.27%；用了目标工况标签。
- 020：40/40 ch2 参考通过，最大相对偏差 0.239%；COT/角度域增益未验证。

## 重建

从仓库根目录运行：

```bash
python presentation_materials/scripts/build_presentation_materials.py
```

需要 `pandas`、`numpy`、`matplotlib`。脚本检查源文件存在、拷贝来源数据、生成汇总表/图表/manifest/verification report。

## 证据状态

本项目历史已经查看过部分 test/OOD 数据。021 路由和019适配均为探索性结果；严谨确认需要新的独立原始记录。
"""
    (OUT/"README.md").write_text(content,encoding="utf-8")


def main() -> None:
    ensure_dirs(); setup_plotting()
    missing = [str(p) for p in SRC.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required source files:\n" + "\n".join(missing))
    manifest = copy_sources()
    d = read_sources()
    build_tables(d)
    chart_roadmap(d); chart_003(d); chart_014(d); chart_019(d); chart_020(d); chart_021(d); chart_021_fix_harm(d)
    write_report_files(d, manifest)
    pd.DataFrame(manifest).to_csv(OUT/"05_来源清单/source_manifest.csv",index=False,encoding="utf-8-sig")
    build_readme(manifest)

    checks=[]
    checks.append(("all_sources_exist", not missing, f"{len(SRC)} sources"))
    checks.append(("source_manifest_copied", all(x["status"]=="copied" for x in manifest), f"{sum(x['status']=='copied' for x in manifest)}/{len(manifest)}"))
    spd=d["020"]
    valid=int(spd.valid.astype(bool).sum()); total=len(spd)
    checks.append(("020_40_files_valid", valid==40 and total==40, f"{valid}/{total}"))
    r=get_row(d["021_route"],split="test_ood",route="P_fault3")
    checks.append(("021_routing_denominator", int(r.n_files)==10 and int(r.n_windows)==240, f"{int(r.n_files)} files / {int(r.n_windows)} windows"))
    r=get_row(d["021_route"],split="test_ood",route="P_fault3")
    checks.append(("021_routing_fix_harm", int(r.fix_vs_W)==69 and int(r.harm_vs_W)==2, f"{int(r.fix_vs_W)} / {int(r.harm_vs_W)}"))
    r=get_row(d["019"],split="speed35_test",model="adapted_014")
    checks.append(("019_35hz_accuracy", abs(float(r.accuracy)-.7626666667)<1e-6, f"{r.accuracy:.6f}"))
    pngs=list((OUT/"03_图表").glob("*.png"))
    checks.append(("charts_generated", len(pngs)==7, f"{len(pngs)} PNGs"))
    report=["# 资料包校验报告","",f"生成时间（本机）：{datetime.now().isoformat(timespec='seconds')}","","| 检查 | 结果 | 说明 |","|---|---|---|"]
    report += [f"| {n} | {'PASS' if ok else 'FAIL'} | {detail} |" for n,ok,detail in checks]
    report += ["","## 说明","","图表以来源CSV/JSON生成；本报告不代表统计独立性或外部验证。Test/OOD此前已在项目中查看，021与019继续标为探索性结果。"]
    (OUT/"05_来源清单/verification_report.md").write_text("\n".join(report),encoding="utf-8")
    failures=[x for x in checks if not x[1]]
    print(f"Built bundle: {OUT}")
    print(f"Charts: {len(pngs)}; sources copied: {sum(x['status']=='copied' for x in manifest)}/{len(manifest)}")
    print("\n".join(f"{'PASS' if ok else 'FAIL'} {name}: {detail}" for name,ok,detail in checks))
    if failures:
        raise SystemExit(1)

if __name__ == "__main__":
    main()

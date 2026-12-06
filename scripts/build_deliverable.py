"""把一期成果整理成一个可直接交给小组查看的文件夹：一期结果/。

    python scripts/build_deliverable.py            # 生成/刷新 一期结果/
    python scripts/build_deliverable.py --no-weights  # 不复制模型权重（省 50 MB）

目录结构：
    一期结果/
      总览.html / README.md
      1_报告/            三份中文报告
      2_图表/            汇总图 + 各实验逐次运行图
      3_数据表/          各实验 summary + 全部运行指标（合并 CSV）
      4_代码/            windgear / scripts / configs / tests / app.py
      5_模型权重/        每个实验每种子的 best.pt（可跑平台）
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "一期结果"

EXPERIMENTS = {
    "synthetic_demo": "1_仿真数据_五分类",
    "wt_binary": "2_真实数据_二分类",
    "wt_5class": "3_真实数据_五分类",
    "wt_split": "4_真实数据_跨工况",
}

TASK_DESC = {
    "synthetic_demo": "仿真数据 · 5 类 · 训练/测试 20–25 r/s，跨工况 35 r/s",
    "wt_binary": "真实数据 · 2 类（正常/断齿）· 工况 1 训练、工况 2 测试",
    "wt_5class": "真实数据 · 5 类 · 工况 1 的 20 文件，测试落在 30/35 r/s",
    "wt_split": "真实数据 · 5 类 · 工况 1 全转速训练，工况 2 测试（跨工况）",
}

MODEL_ZH = {"cnn1d": "CNN1D", "resnet1d": "ResNet1D", "caresnet": "CAResNet"}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------- #
# 收集
# --------------------------------------------------------------------------- #
def collect_metrics() -> pd.DataFrame:
    """把所有 metrics.json 拍平成一张长表。"""
    rows = []
    for exp in EXPERIMENTS:
        for mf in sorted((ROOT / "outputs" / exp).glob("*/seed*/metrics.json")):
            model = mf.parent.parent.name
            seed = int(mf.parent.name.replace("seed", ""))
            m = json.loads(mf.read_text(encoding="utf-8"))
            for split in ("test", "ood"):
                block = m.get(split)
                if not block:
                    continue
                for ver in ("V0", "V2"):
                    b = block.get(ver, {})
                    sel = block.get("selective", {})
                    rows.append({
                        "实验": EXPERIMENTS[exp],
                        "任务": TASK_DESC[exp],
                        "模型": MODEL_ZH.get(model, model),
                        "seed": seed,
                        "划分": "测试集" if split == "test" else "跨工况/域外",
                        "版本": "原始 softmax" if ver == "V0" else "校准 + 熵",
                        "准确率": b.get("accuracy"),
                        "Macro-F1": b.get("macro_f1"),
                        "ECE": b.get("ece"),
                        "NLL": b.get("nll"),
                        "Brier": b.get("brier"),
                        "AUROC(err)": b.get("auroc_err"),
                        "AURC": b.get("aurc"),
                        "接受率": sel.get("coverage") if ver == "V2" else None,
                        "接受集风险": sel.get("selective_risk") if ver == "V2" else None,
                        "温度 T": m.get("temperature"),
                    })
    df = pd.DataFrame(rows)
    num = ["准确率", "Macro-F1", "ECE", "NLL", "Brier", "AUROC(err)", "AURC",
           "接受率", "接受集风险", "温度 T"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def mean_table(df: pd.DataFrame) -> pd.DataFrame:
    """每个实验 × 模型 × 划分的均值（跨 seed）。"""
    key = ["实验", "模型", "划分"]
    g = df.groupby(key)
    out = pd.DataFrame({
        "准确率": g.apply(lambda d: d.loc[d["版本"] == "校准 + 熵", "准确率"].mean(), include_groups=False),
        "ECE_校准前": g.apply(lambda d: d.loc[d["版本"] == "原始 softmax", "ECE"].mean(), include_groups=False),
        "ECE_校准后": g.apply(lambda d: d.loc[d["版本"] == "校准 + 熵", "ECE"].mean(), include_groups=False),
        "NLL_校准前": g.apply(lambda d: d.loc[d["版本"] == "原始 softmax", "NLL"].mean(), include_groups=False),
        "NLL_校准后": g.apply(lambda d: d.loc[d["版本"] == "校准 + 熵", "NLL"].mean(), include_groups=False),
        "AURC": g.apply(lambda d: d.loc[d["版本"] == "校准 + 熵", "AURC"].mean(), include_groups=False),
        "接受率": g.apply(lambda d: d.loc[d["版本"] == "校准 + 熵", "接受率"].mean(), include_groups=False),
        "接受集风险": g.apply(lambda d: d.loc[d["版本"] == "校准 + 熵", "接受集风险"].mean(), include_groups=False),
    }).reset_index()
    return out.round(4)


# --------------------------------------------------------------------------- #
# 汇总图
# --------------------------------------------------------------------------- #
def _bar_pair(ax, before, after, labels, title, ylabel):
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, before, w, label="校准前", color="#d95f02", alpha=0.85)
    ax.bar(x + w / 2, after, w, label="校准后", color="#1b9e77", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def fig_ece_all(mt: pd.DataFrame, path: Path) -> None:
    d = mt[mt["划分"] == "测试集"]
    labels = [f"{r['实验'].split('_', 1)[1]}\n{r['模型']}" for _, r in d.iterrows()]
    fig, ax = plt.subplots(figsize=(11, 4), dpi=130)
    _bar_pair(ax, d["ECE_校准前"].to_numpy(), d["ECE_校准后"].to_numpy(), labels,
              "各实验 ECE：温度校准前后（测试集，跨 seed 均值）", "ECE（越小越好）")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_accuracy_all(mt: pd.DataFrame, path: Path) -> None:
    d = mt[mt["划分"] == "测试集"].copy()
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=130)
    exps = list(dict.fromkeys(d["实验"]))
    width = 0.26
    for i, model in enumerate(["CNN1D", "ResNet1D", "CAResNet"]):
        vals, pos = [], []
        for j, exp in enumerate(exps):
            row = d[(d["实验"] == exp) & (d["模型"] == model)]
            if row.empty:
                continue
            vals.append(float(row["准确率"].iloc[0]))
            pos.append(j + (i - 1) * width)
        ax.bar(pos, vals, width, label=model)
    ax.set_xticks(range(len(exps)))
    ax.set_xticklabels([e.split("_", 1)[1] for e in exps], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("准确率")
    ax.set_title("各实验准确率对比（校准不改变准确率）")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_real_ece(mt: pd.DataFrame, path: Path) -> None:
    d = mt[(mt["实验"].str.startswith("真实")) & (mt["划分"] == "测试集")]
    labels = [f"{r['实验'].split('_', 1)[1]}\n{r['模型']}" for _, r in d.iterrows()]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=130)
    _bar_pair(ax, d["ECE_校准前"].to_numpy(), d["ECE_校准后"].to_numpy(), labels,
              "真实数据：校准前 vs 校准后 ECE", "ECE")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_summary_combo(mt: pd.DataFrame, path: Path) -> None:
    """三联图（按实验取模型均值）：准确率 / ECE 前后 / 自动接受率。"""
    d = mt[mt["划分"] == "测试集"]
    g = d.groupby("实验", sort=False).agg(
        acc=("准确率", "mean"),
        ece0=("ECE_校准前", "mean"),
        ece1=("ECE_校准后", "mean"),
        cov=("接受率", "mean"),
    ).reset_index()
    labels = [e.split("_", 1)[1] for e in g["实验"]]
    x = np.arange(len(g))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), dpi=130)
    axes[0].bar(x, g["acc"], color="#4c72b0")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("准确率（模型均值）")

    axes[1].bar(x - 0.2, g["ece0"], 0.4, label="校准前", color="#d95f02")
    axes[1].bar(x + 0.2, g["ece1"], 0.4, label="校准后", color="#1b9e77")
    axes[1].set_title("ECE（模型均值）")
    axes[1].legend(fontsize=8)

    axes[2].bar(x, g["cov"] * 100, color="#8172b2")
    axes[2].set_ylim(0, 105)
    axes[2].set_title("自动接受率 %（模型均值）")

    for i, ax in enumerate(axes):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        if i:
            pass
    fig.suptitle("一期结果总览：四个实验（测试集，跨 seed 均值）", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)




CONFIG_OF = {
    "synthetic_demo": "configs/synthetic.json",
    "wt_binary": "configs/wt_binary.json",
    "wt_5class": "configs/wt_5class.json",
    "wt_split": "configs/wt_split_5class.json",
}


def class_names_of(exp: str) -> list[str]:
    cfg = json.loads((ROOT / CONFIG_OF[exp]).read_text(encoding="utf-8"))
    return list(cfg["data"]["class_names"])


def collect_per_class() -> pd.DataFrame:
    rows = []
    for exp in EXPERIMENTS:
        names = class_names_of(exp)
        for mf in sorted((ROOT / "outputs" / exp).glob("*/seed*/metrics.json")):
            model = MODEL_ZH.get(mf.parent.parent.name, mf.parent.parent.name)
            seed = int(mf.parent.name.replace("seed", ""))
            m = json.loads(mf.read_text(encoding="utf-8"))
            for split in ("test", "ood"):
                block = m.get(split) or {}
                for item in block.get("per_class") or []:
                    idx = item.get("class_index")
                    rows.append({
                        "实验": EXPERIMENTS[exp],
                        "模型": model,
                        "seed": seed,
                        "划分": "测试集" if split == "test" else "跨工况/域外",
                        "类别": names[idx] if idx is not None and idx < len(names) else str(idx),
                        "准确率": item.get("accuracy"),
                        "平均熵": item.get("mean_entropy"),
                        "样本数": item.get("n"),
                    })
    df = pd.DataFrame(rows)
    for c in ("准确率", "平均熵", "样本数"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def build_split_manifest() -> pd.DataFrame:
    import re
    rows = []
    for label, root in (("跨工况(wt_split)", "data/wt_split"),
                        ("五分类(wt_5class)", "data/wt_5class"),
                        ("二分类(wt_binary)", "data/wt_binary")):
        base = ROOT / root
        if not base.exists():
            continue
        for f in sorted(base.rglob("*.MAT")):
            parts = f.relative_to(base).parts
            split = parts[0] if len(parts) == 3 else "-"
            cls = parts[1] if len(parts) == 3 else parts[0]
            m = re.match(r"[A-Za-z](\d)_(\d{2})", f.name)
            rows.append({
                "实验": label,
                "划分": split,
                "类别": cls,
                "工况": int(m.group(1)) if m else None,
                "转速": int(m.group(2)) if m else None,
                "文件": f.name,
                "大小MB": round(f.stat().st_size / 2 ** 20, 1),
            })
    return pd.DataFrame(rows)


def fig_per_class(pc: pd.DataFrame, path: Path) -> None:
    d = pc[(pc["实验"] == "4_真实数据_跨工况") & (pc["划分"] == "测试集")]
    g = d.groupby(["类别", "模型"], sort=False)["准确率"].mean().reset_index()
    classes = list(dict.fromkeys(d["类别"]))
    models = ["CNN1D", "ResNet1D", "CAResNet"]
    x = np.arange(len(classes))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=130)
    for i, model in enumerate(models):
        vals = [float(g[(g["类别"] == c) & (g["模型"] == model)]["准确率"].iloc[0])
                if not g[(g["类别"] == c) & (g["模型"] == model)].empty else 0.0
                for c in classes]
        ax.bar(x + (i - 1) * w, vals, w, label=model)
    ax.axhline(0.2, ls="--", lw=1, color="#888")
    ax.text(len(classes) - 0.5, 0.21, "随机水平 20%", fontsize=7, color="#666", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=12)
    ax.set_ylabel("逐类准确率")
    ax.set_ylim(0, 1.0)
    ax.set_title("跨工况五分类：各类准确率（测试集，跨 seed 均值）")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# HTML / README
# --------------------------------------------------------------------------- #
def build_html(mt: pd.DataFrame, path: Path) -> None:
    def table(df: pd.DataFrame) -> str:
        return df.to_html(index=False, float_format=lambda v: f"{v:.4f}", border=0,
                          classes="tbl", escape=False)

    rows = []
    for _, r in mt.iterrows():
        delta = (r["ECE_校准后"] - r["ECE_校准前"]) if pd.notna(r["ECE_校准前"]) else np.nan
        arrow = "↓" if delta < 0 else ("↑" if delta > 0 else "=")
        rows.append({
            "实验": r["实验"].split("_", 1)[1],
            "模型": r["模型"],
            "划分": r["划分"],
            "准确率": r["准确率"],
            "ECE 前": r["ECE_校准前"],
            "ECE 后": r["ECE_校准后"],
            "变化": f"{arrow} {abs(delta):.3f}" if pd.notna(delta) else "-",
            "接受率": r["接受率"],
            "接受集风险": r["接受集风险"],
        })
    df = pd.DataFrame(rows)
    test_df = df[df["划分"] == "测试集"].drop(columns=["划分"])
    ood_df = df[df["划分"] != "测试集"].drop(columns=["划分"])

    html = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<title>一期结果总览 · 风电齿轮箱不确定性诊断</title>
<style>
  body {{ font-family: "Microsoft YaHei", system-ui, sans-serif; margin: 0 auto;
         max-width: 1180px; padding: 28px 20px 60px; color: #1c1c1c; background: #fbfbfd; }}
  h1 {{ font-size: 26px; margin-bottom: 6px; }}
  h2 {{ font-size: 19px; margin-top: 34px; border-left: 4px solid #1b9e77; padding-left: 10px; }}
  .sub {{ color: #666; font-size: 13px; margin-bottom: 22px; }}
  .cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 18px 0 8px; }}
  .card {{ flex: 1 1 220px; background: #fff; border: 1px solid #e6e6ee; border-radius: 10px;
           padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }}
  .card .k {{ font-size: 12px; color: #777; }}
  .card .v {{ font-size: 22px; font-weight: 600; margin-top: 4px; color: #12503c; }}
  .card .d {{ font-size: 12px; color: #666; margin-top: 6px; line-height: 1.5; }}
  img {{ max-width: 100%; border: 1px solid #e6e6ee; border-radius: 8px; margin: 10px 0 4px;
         background: #fff; }}
  table.tbl {{ border-collapse: collapse; width: 100%; font-size: 13px; background: #fff;
               border: 1px solid #e6e6ee; border-radius: 8px; overflow: hidden; }}
  table.tbl th {{ background: #f1f5f3; text-align: left; padding: 8px 10px; font-weight: 600; }}
  table.tbl td {{ padding: 7px 10px; border-top: 1px solid #eee; }}
  table.tbl tr:nth-child(even) td {{ background: #fafafa; }}
  code {{ background: #f0f0f4; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  .note {{ background: #fff8e6; border: 1px solid #f0dcae; border-radius: 8px; padding: 12px 14px;
           font-size: 13px; line-height: 1.7; }}
  ul {{ line-height: 1.9; font-size: 14px; }}
</style>
<h1>一期结果总览 · 风电齿轮箱不确定性诊断</h1>
<div class="sub">任务链路：故障分类 → 不确定性评估 → 可信诊断（校准 + 预测熵 + 阈值决策）</div>

<div class="cards">
  <div class="card"><div class="k">仿真数据（3 模型 × 3 种子）</div>
    <div class="v">90.0% / 96.8% / 95.2%</div>
    <div class="d">CNN1D / ResNet1D / CAResNet 域内准确率；跨工况 66%–79%</div></div>
  <div class="card"><div class="k">真实数据 · 二分类</div>
    <div class="v">99.7% / 96.4% / 92.3%</div>
    <div class="d">工况 1 训练、工况 2 测试；ECE 8.7%→2.2%（CNN1D）</div></div>
  <div class="card"><div class="k">真实数据 · 五分类跨转速（20 文件）</div>
    <div class="v">63% – 70%</div>
    <div class="d">测试落在未见转速；ECE 最高 0.32，校准后降约一半</div></div>
  <div class="card"><div class="k">真实数据 · 五分类跨工况（40 文件）</div>
    <div class="v">50.6% – 55.7%</div>
    <div class="d">未见工况下准确率接近随机水平的两倍；ECE 0.40 → 0.10</div></div>
</div>

<h2>1. 总览</h2>
<img src="2_图表/0_总览/01_总览三联图.png">
<img src="2_图表/0_总览/02_各实验ECE对比.png">

<h2>2. 测试集指标（跨 seed 均值）</h2>
{table(test_df)}

<h2>3. 跨工况 / 域外指标</h2>
{ood_df.to_html(index=False, float_format=lambda v: f"{v:.4f}", border=0, classes="tbl") if len(ood_df) else "<p>本次真实数据实验没有单独的域外划分（二分类/五分类的测试集本身就是未见工况）。</p>"}

<h2>4. 跨工况五分类：哪几类崩了</h2>
<img src="2_图表/0_总览/05_跨工况逐类准确率.png">
<p class="sub">工况 1 训练、工况 2 测试。五类里没有一类能稳定到 80%，
最差的两类已经接近随机水平——模型学到的是工况特征，不是故障特征。</p>

<h2>5. 真实数据校准效果</h2>
<img src="2_图表/0_总览/03_真实数据ECE.png">

<h2>6. 结论</h2>
<ul>
  <li><b>校准不改变准确率，只改变概率质量</b>：所有实验的准确率在 V0/V2 完全一致。</li>
  <li><b>校准的价值取决于模型是否经常错</b>：仿真与真实二分类上模型接近全对，温度缩放对 ECE 可降可升；
      真实五分类跨工况下模型严重过度自信（ECE 0.26–0.40），温度缩放把 ECE 降到 0.08–0.10（相对降 70%–80%）。</li>
  <li><b>"跨工况"比"跨转速"难得多</b>：跨转速五分类 63%–70%，跨工况只有 50.6%–55.7%，
      而训练集 val 准确率 97%–99%。同一类同一转速下，工况 1/2 的振动通道频谱形状完全不同
      （healthy 主峰 12.0 kHz、峭度 12.8 对 1.09 kHz、峭度 3.5）——这是"学到了工况"的直接证据。</li>
  <li><b>熵能挑出错误样本</b>：仿真 AUROC(err) 0.89–0.92；跨工况 AURC 0.32–0.35（随机约 0.47），
      排序能力有限但确实存在。</li>
  <li><b>阈值决策在"模型很差"时会退化成几乎全拒</b>：risk 模式按校准集风险选阈值，
      校准集本身错误多时接受率会掉到 1%–13%——工程上应改为"目标覆盖率 + 风险上限"双约束。</li>
  <li><b>当前五分类不能跨工况部署</b>，下一步需要领域自适应（按工况归一化 / 条件对抗 / 把工况作为输入）。</li>
</ul>

<div class="note">
  <b>怎么看这个文件夹</b>：<br>
  · <code>1_报告/</code>：三份中文报告（仿真不确定性、论文启示改进、真实数据验证），建议先看真实数据那份；<br>
  · <code>2_图表/</code>：<code>0_总览</code> 是汇总图，其余按实验/模型/种子存放每次运行的可靠性图、风险—覆盖率曲线、熵分布、混淆矩阵；<br>
  · <code>3_数据表/</code>：各实验 summary、<code>全部运行指标_明细/汇总.csv</code>、
    <code>逐类别准确率.csv</code>、<code>数据划分清单.csv</code>；<br>
  · <code>4_代码/</code>：完整可复现代码；<code>5_模型权重/</code>：每个实验每种子的 best.pt，可跑诊断平台。
</div>

<script>document.querySelectorAll('td').forEach(td => {{}});</script>
</html>
"""
    path.write_text(html, encoding="utf-8")


def build_readme(mt: pd.DataFrame, path: Path, weights: bool) -> None:
    d = mt[mt["划分"] == "测试集"]
    lines = ["# 一期结果（风电齿轮箱不确定性诊断）", "",
             "本目录是阶段一的可视化与数据汇总，供小组评审使用。", "",
             "## 目录", "",
             "| 目录 | 内容 |", "|---|---|",
             "| `总览.html` | 一页看完：总览图 + 指标表 + 结论（浏览器直接打开） |",
             "| `1_报告/` | 三份中文报告：仿真数据、论文启示改进、真实数据验证 |",
             "| `2_图表/0_总览/` | 汇总图（总览三联图、各实验 ECE 对比、真实数据 ECE） |",
             "| `2_图表/1_仿真数据_五分类/` | 每个模型 × 种子的可靠性图、风险—覆盖率、熵分布、混淆矩阵 |",
             "| `2_图表/2_真实数据_二分类/` | 同上（真实数据 8 文件，跨工况测试） |",
             "| `2_图表/3_真实数据_五分类/` | 同上（真实数据 20 文件，跨转速测试） |",
             "| `2_图表/4_真实数据_跨工况/` | 同上（真实数据 40 文件，工况 1 训练、工况 2 测试） |",
             "| `3_数据表/` | 各实验 `summary.csv` / `summary_mean_std.csv` / `summary.md` |",
             "| `3_数据表/全部运行指标.csv` | 所有实验 × 模型 × 种子 × 划分的明细，可直接透视 |",
             "| `3_数据表/论文改进分析/` | 校准方法对比、认知不确定性、门控聚合、精修器结果 |",
             "| `4_代码/` | `windgear/`、`scripts/`、`configs/`、`tests/`、`app.py` |",
             "| `5_模型权重/` | 每个实验每种子的 `best.pt`（可跑 `scripts/run_app.py`） |",
             "", "## 关键数字（测试集，跨 seed 均值）", ""]
    hdr = "| 实验 | 模型 | 准确率 | ECE 前 | ECE 后 | 接受率 | 接受集风险 |"
    lines += [hdr, "|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        lines.append(
            f"| {r['实验'].split('_', 1)[1]} | {r['模型']} | {r['准确率']:.4f} |"
            f" {r['ECE_校准前']:.4f} | {r['ECE_校准后']:.4f} |"
            f" {r['接受率']:.3f} | {r['接受集风险']:.4f} |")
    lines += ["", "## 复现", "",
              "```bash",
              "python scripts/run_experiment.py --config configs/synthetic.json \\",
              "    --models cnn1d resnet1d caresnet --seeds 0 1 2 --exp synthetic_demo",
              "python scripts/run_app.py        # 诊断平台 http://localhost:8501",
              "python scripts/build_deliverable.py   # 重新生成本目录",
              "```", "",
              "> 说明：真实数据来自 WT-Planetary 公开数据集（约 18 GB），未随目录分发；",
              "> 可用 `scripts/download_wt_parallel.py` 重新下载。", "",
              f"> 模型权重：{'已包含' if weights else '未包含（生成时用了 --no-weights）'}。"]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# 复制
# --------------------------------------------------------------------------- #
def copy_tree(src: Path, dst: Path, skip: tuple[str, ...] = ()) -> None:
    shutil.copytree(src, dst, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", *skip))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-weights", action="store_true")
    ap.add_argument("--clean", action="store_true", help="先删除旧目录")
    args = ap.parse_args()

    if args.clean and OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("1_报告", "2_图表/0_总览", "3_数据表/论文改进分析", "4_代码", "5_模型权重"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # 1) 报告
    for name in ("uncertainty_report.md", "paper_inspired_improvements.md",
                 "real_data_smoke_test.md"):
        src = ROOT / "reports" / name
        if src.exists():
            shutil.copy2(src, OUT / "1_报告" / {
                "uncertainty_report.md": "01_仿真数据_不确定性报告.md",
                "paper_inspired_improvements.md": "02_论文启示与改进.md",
                "real_data_smoke_test.md": "03_真实数据验证.md",
            }[name])

    # 2) 图表
    for exp, label in EXPERIMENTS.items():
        base = ROOT / "outputs" / exp
        if not base.exists():
            continue
        dst = OUT / "2_图表" / label
        dst.mkdir(parents=True, exist_ok=True)
        for png in base.glob("*.png"):
            (dst / "_汇总").mkdir(exist_ok=True)
            shutil.copy2(png, dst / "_汇总" / png.name)
        for run in sorted(base.glob("*/seed*")):
            target = dst / MODEL_ZH.get(run.parent.name, run.parent.name) / run.name
            target.mkdir(parents=True, exist_ok=True)
            for png in run.glob("*.png"):
                shutil.copy2(png, target / png.name)

    q = ROOT / "outputs" / "quality"
    if q.exists():
        copy_tree(q, OUT / "2_图表" / "0_总览" / "数据质量")

    # 3) 数据表
    for exp, label in EXPERIMENTS.items():
        for name in ("summary.csv", "summary_mean_std.csv", "summary.md"):
            src = ROOT / "outputs" / exp / name
            if src.exists():
                shutil.copy2(src, OUT / "3_数据表" / f"{label}_{name}")
    ana = ROOT / "outputs" / "analysis"
    if ana.exists():
        for f in ana.iterdir():
            if f.is_file() and f.suffix in {".csv", ".md"}:
                shutil.copy2(f, OUT / "3_数据表" / "论文改进分析" / f.name)

    # 4) 代码
    for item in ("windgear", "scripts", "configs", "tests"):
        src = ROOT / item
        if src.exists():
            copy_tree(src, OUT / "4_代码" / item)
    for f in ("app.py", "requirements.txt", "README.md", ".gitignore"):
        src = ROOT / f
        if src.exists():
            shutil.copy2(src, OUT / "4_代码" / f)

    # 5) 模型权重
    if not args.no_weights:
        for exp in EXPERIMENTS:
            for ckpt in (ROOT / "outputs" / exp).glob("*/seed*/best.pt"):
                model = MODEL_ZH.get(ckpt.parent.parent.name, ckpt.parent.parent.name)
                dst = OUT / "5_模型权重" / EXPERIMENTS[exp] / model / ckpt.parent.name
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ckpt, dst / "best.pt")

    # 6) 汇总表与图
    detail = collect_metrics()
    detail.to_csv(OUT / "3_数据表" / "全部运行指标_明细.csv", index=False, encoding="utf-8-sig")
    mt = mean_table(detail)
    mt.to_csv(OUT / "3_数据表" / "全部运行指标_汇总.csv", index=False, encoding="utf-8-sig")
    fig_summary_combo(mt, OUT / "2_图表" / "0_总览" / "01_总览三联图.png")
    fig_ece_all(mt, OUT / "2_图表" / "0_总览" / "02_各实验ECE对比.png")
    fig_real_ece(mt, OUT / "2_图表" / "0_总览" / "03_真实数据ECE.png")
    fig_accuracy_all(mt, OUT / "2_图表" / "0_总览" / "04_各实验准确率.png")
    pc = collect_per_class()
    pc.to_csv(OUT / "3_数据表" / "逐类别准确率.csv", index=False, encoding="utf-8-sig")
    fig_per_class(pc, OUT / "2_图表" / "0_总览" / "05_跨工况逐类准确率.png")
    manifest = build_split_manifest()
    manifest.to_csv(OUT / "3_数据表" / "数据划分清单.csv", index=False, encoding="utf-8-sig")
    build_html(mt, OUT / "总览.html")
    build_readme(mt, OUT / "README.md", weights=not args.no_weights)

    n_files = sum(1 for _ in OUT.rglob("*") if _.is_file())
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 2 ** 20
    print(f"已生成 {OUT}")
    print(f"文件 {n_files} 个，共 {size:.1f} MB")
    print(mt.to_string(index=False))


if __name__ == "__main__":
    main()

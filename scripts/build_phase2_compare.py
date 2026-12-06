from __future__ import annotations

import glob
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "二期结果"
ZIP = Path(r"C:\Users\nitro\Downloads\一期结果.zip")


def fix(name: str) -> str:
    try:
        return name.encode("cp437").decode("gbk")
    except Exception:
        return name


def read_phase1(suffix: str) -> pd.DataFrame:
    z = zipfile.ZipFile(ZIP)
    for n in z.namelist():
        if fix(n).endswith(suffix):
            return pd.read_csv(z.open(n), encoding="utf-8-sig")
    raise FileNotFoundError(suffix)


def new_model(model: str, split: str) -> dict:
    rows = []
    for p in glob.glob(str(ROOT / "outputs/wt_5class_ud" / model / "seed*" / "metrics.json")):
        m = json.loads(Path(p).read_text(encoding="utf-8"))
        b = m["test"] if split == "test" else m["ood"]
        rows.append({
            "acc": b["V2"]["accuracy"],
            "f1": b["V2"]["macro_f1"],
            "ece0": b["V0"]["ece"],
            "ece": b["V2"]["ece"],
            "aurc": b["V2"]["aurc"],
            "coverage": m["threshold"]["calib_coverage"],
            "viol": bool(m["threshold"].get("risk_violation", False)),
        })
    d = pd.DataFrame(rows)
    return {
        "n": len(d),
        "acc": d.acc.mean(), "acc_std": d.acc.std(ddof=1),
        "f1": d.f1.mean(),
        "ece0": d.ece0.mean(), "ece": d.ece.mean(),
        "aurc": d.aurc.mean(),
        "cov": d["coverage"].mean(), "viol": f"{int(d.viol.sum())}/{len(d)}",
    }


p1_20 = read_phase1("3_真实数据_五分类_summary.csv")
p1_40 = read_phase1("4_真实数据_跨工况_summary.csv")

p1c20 = p1_20[p1_20.model == "caresnet"]
p1c40 = p1_40[p1_40.model == "caresnet"]
m0 = new_model("caresnet", "test")
m4 = new_model("caresnet_ud_m4", "test")
m5 = new_model("caresnet_ud_m5", "test")
m4o = new_model("caresnet_ud_m4", "ood")
m5o = new_model("caresnet_ud_m5", "ood")

rows = [
    {
        "来源": "一期", "数据口径": "20 文件，cond1；test 30/35", "模型": "CAResNet",
        "种子数": len(p1c20), "test_acc_mean": p1c20.accuracy.mean(),
        "test_acc_std": p1c20.accuracy.std(ddof=1), "test_macro_f1": p1c20.macro_f1.mean(),
        "test_ece_before": p1c20.ece_before.mean(), "test_ece_after": p1c20.ece_after.mean(),
        "test_aurc": p1c20.aurc.mean(), "test_coverage": p1c20.selective_coverage.mean(),
        "test_risk_violation": "n/a", "ood_acc_mean": np.nan, "ood_acc_std": np.nan,
        "ood_ece_after": np.nan, "ood_aurc": np.nan,
        "备注": "risk 阈值模式，覆盖率接近 0；不可与新 hybrid 直接比接受率",
    },
    {
        "来源": "二期", "数据口径": "25 文件；test cond1 35", "模型": "M0 CAResNet",
        "种子数": m0["n"], "test_acc_mean": m0["acc"], "test_acc_std": m0["acc_std"],
        "test_macro_f1": m0["f1"], "test_ece_before": m0["ece0"], "test_ece_after": m0["ece"],
        "test_aurc": m0["aurc"], "test_coverage": m0["cov"], "test_risk_violation": m0["viol"],
        "ood_acc_mean": np.nan, "ood_acc_std": np.nan,
        "ood_ece_after": np.nan, "ood_aurc": np.nan,
        "备注": "test 只含 35 r/s；与一期 30/35 混合不完全同口径",
    },
    {
        "来源": "二期", "数据口径": "25 文件；test cond1 35 + OOD cond2 20", "模型": "M4 FEM固定门",
        "种子数": m4["n"], "test_acc_mean": m4["acc"], "test_acc_std": m4["acc_std"],
        "test_macro_f1": m4["f1"], "test_ece_before": m4["ece0"], "test_ece_after": m4["ece"],
        "test_aurc": m4["aurc"], "test_coverage": m4["cov"], "test_risk_violation": m4["viol"],
        "ood_acc_mean": m4o["acc"], "ood_acc_std": m4o["acc_std"],
        "ood_ece_after": m4o["ece"], "ood_aurc": m4o["aurc"],
        "备注": "新 UD 变体；OOD 只有 cond2 20 r/s",
    },
    {
        "来源": "二期", "数据口径": "25 文件；test cond1 35 + OOD cond2 20", "模型": "M5 FEM不确定门",
        "种子数": m5["n"], "test_acc_mean": m5["acc"], "test_acc_std": m5["acc_std"],
        "test_macro_f1": m5["f1"], "test_ece_before": m5["ece0"], "test_ece_after": m5["ece"],
        "test_aurc": m5["aurc"], "test_coverage": m5["cov"], "test_risk_violation": m5["viol"],
        "ood_acc_mean": m5o["acc"], "ood_acc_std": m5o["acc_std"],
        "ood_ece_after": m5o["ece"], "ood_aurc": m5o["aurc"],
        "备注": "M5 未稳定优于 M4；OOD 为 cond2 20 r/s",
    },
    {
        "来源": "一期", "数据口径": "40 文件，cond1 训练 / cond2 留出；OOD 30/35",
        "模型": "CAResNet", "种子数": len(p1c40),
        "test_acc_mean": p1c40.accuracy.mean(), "test_acc_std": p1c40.accuracy.std(ddof=1),
        "test_macro_f1": p1c40.macro_f1.mean(), "test_ece_before": p1c40.ece_before.mean(),
        "test_ece_after": p1c40.ece_after.mean(), "test_aurc": p1c40.aurc.mean(),
        "test_coverage": p1c40.selective_coverage.mean(), "test_risk_violation": "n/a",
        "ood_acc_mean": p1c40.ood_accuracy.mean(), "ood_acc_std": p1c40.ood_accuracy.std(ddof=1),
        "ood_ece_after": p1c40.ood_ece_after.mean(), "ood_aurc": p1c40.ood_aurc.mean(),
        "备注": "OOD 是 cond2 30/35（更难）；二期 OOD 是 cond2 20，不能直接说提升",
    },
]
df = pd.DataFrame(rows)
df.to_csv(OUT / "03_数据表" / "一期二期对比.csv", index=False, encoding="utf-8-sig")

lines = [
    "# 一期 vs 二期：可比与不可比",
    "",
    "> 下表中一期数字取自 `一期结果.zip` 的 `3_真实数据_五分类_summary.csv` 与",
    "> `4_真实数据_跨工况_summary.csv`；二期数字取自本轮 `summary.csv` / `metrics.json`。",
    "> 两期的数据划分、测试转速和模型口径不同，**不是受控对照**。",
    "",
    "| 来源 | 数据口径 | 模型 | 种子 | test Acc | ECE(after) | AURC | OOD Acc |",
    "|---|---|---|---|---|---|---|---|",
]
for r in rows:
    def f(x, nd=4):
        return "-" if pd.isna(x) else f"{x:.{nd}f}"
    lines.append(
        f"| {r['来源']} | {r['数据口径']} | {r['模型']} | {r['种子数']} | "
        f"{f(r['test_acc_mean'])} ± {f(r['test_acc_std'])} | {f(r['test_ece_after'])} | "
        f"{f(r['test_aurc'])} | {f(r['ood_acc_mean'])} |"
    )
lines += [
    "",
    "## 怎么读",
    "",
    "1. **20 文件 CAResNet 对比**：二期 M0 的 Accuracy 约 65.9%，高于一期的 64.6%；",
    "   校准后 ECE 约 0.111，优于一期的 0.165；但 AURC 0.214 比一期的 0.186 差。",
    "   即“分类略好、校准更好、错误排序更差”，且 test 转速口径不同（一期 30/35，二期 35）。",
    "2. **40 文件跨工况不是同口径**：一期 OOD 是 cond2 30/35，二期 OOD 只有 cond2 20；",
    "   二期的 M4 OOD 57.9% 看起来高，但不能据此说超过一期。",
    "3. **一期没有本轮 M1–M5 结构**：一期的 M1–M5 是输出端后处理编号（V0/V1/V2），",
    "   与本轮双重不确定性 + FEM + 门控不是同一模型，不能按编号比较。",
    "4. **阈值口径不同**：一期 20 文件实验用 risk 阈值，覆盖率接近 0%；本轮 hybrid 保留",
    "   52%–80% 覆盖，多数仍标 `risk_violation`。接受率和接受集风险不能横向对比。",
]
(OUT / "01_报告" / "04_一期对比.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(df.round(4).to_string(index=False))
print("written")

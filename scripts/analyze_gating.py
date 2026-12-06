"""门控聚合实验：用不确定性做"权重/门"，把窗口级结果合成记录级结论。

对应 UDNet 的门控思想：

    HF_m = (1 - U_m) * HF_{m-1} + U_m * EF_m

在诊断里没有隐层特征，但有一条天然的层级：**窗口 → 记录**。
不确定的窗口不应该和确定的窗口等权投票，因此把 U 当作门：

* 记录级：p_file = Σ_i w_i p_i / Σ_i w_i， w_i = 1 - û_i  （û 为归一化熵）
* 窗口级（迭代平滑）：p_i' = (1-α_i) p_i + α_i * mean(p_{i-1}, p_{i+1})，
  α_i = û_i —— 不确定的窗口向邻居借信息，确定的窗口保持不变。
  这就是"门控迭代"在序列上的最小实现。

评估只用已保存的 predictions.csv / predictions_ood.csv，不需要重新前向。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _norm_unc(u: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(u, 5), np.percentile(u, 95)
    return np.clip((u - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def _probs(df: pd.DataFrame, class_names) -> np.ndarray:
    return df[[f"p_{c}" for c in class_names]].to_numpy()


def aggregate_file(df: pd.DataFrame, class_names, strategy: str) -> dict:
    p = _probs(df, class_names)
    u = _norm_unc(df["entropy"].to_numpy())
    if strategy == "mean":
        w = np.ones(len(p))
    elif strategy == "gate_linear":          # w = 1 - û
        w = 1.0 - u
    elif strategy == "gate_exp":             # w = exp(-û / 0.3)
        w = np.exp(-u / 0.3)
    elif strategy == "gate_sharp":           # w = (1 - û)^2
        w = (1.0 - u) ** 2
    elif strategy == "top50":                # 只保留最确定的 50% 窗口
        k = max(1, len(p) // 2)
        idx = np.argsort(df["entropy"].to_numpy())[:k]
        p, w = p[idx], np.ones(k)
    else:
        raise ValueError(strategy)
    agg = (p * w[:, None]).sum(axis=0) / max(w.sum(), 1e-12)
    return {
        "pred": int(agg.argmax()),
        "prob": float(agg.max()),
        "correct": int(agg.argmax() == int(df["y_true"].iloc[0])),
        "n_windows": len(p),
    }


def smooth_windows(df: pd.DataFrame, class_names, alpha_scale: float = 1.0) -> np.ndarray:
    """按记录内顺序做一次门控邻域平滑（与 service.py 一致：记录内分位归一化）。"""
    p = _probs(df, class_names)
    p = p / p.sum(axis=1, keepdims=True)
    out = p.copy()
    for _, idx in df.groupby("file", sort=False).indices.items():
        q = p[idx]
        u = _norm_unc(df["entropy"].to_numpy()[idx]) * alpha_scale
        if len(q) < 3:
            continue
        nb = 0.5 * (np.vstack([q[0], q[:-1]]) + np.vstack([q[1:], q[-1]]))
        r = (1.0 - u)[:, None] * q + u[:, None] * nb
        out[idx] = r / r.sum(axis=1, keepdims=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="outputs/synthetic_demo")
    ap.add_argument("--out", default="outputs/analysis")
    args = ap.parse_args()

    exp = ROOT / args.exp
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    class_names = ["healthy", "broken", "missing_tooth", "root_crack", "wear"]

    rows, win_rows = [], []
    for pred_file in sorted(exp.glob("*/seed*/predictions.csv")):
        model, seed_s = pred_file.parts[-3], pred_file.parts[-2]
        seed = int(seed_s.replace("seed", ""))
        ood_file = pred_file.with_name("predictions_ood.csv")
        for split, f in (("test", pred_file), ("test_ood", ood_file)):
            if not f.exists():
                continue
            df = pd.read_csv(f)
            # 窗口级：基线 vs 门控平滑
            p = _probs(df, class_names)
            base = (p.argmax(axis=1) == df["y_true"].to_numpy()).mean()
            sm = smooth_windows(df, class_names)
            after = (sm.argmax(axis=1) == df["y_true"].to_numpy()).mean()
            win_rows.append({"model": model, "seed": seed, "split": split,
                             "window_acc": base, "window_acc_smoothed": after})

            for strategy in ("mean", "gate_linear", "gate_exp", "gate_sharp", "top50"):
                res = [aggregate_file(g, class_names, strategy)
                       for _, g in df.groupby("file", sort=False)]
                acc = np.mean([r["correct"] for r in res])
                rows.append({"model": model, "seed": seed, "split": split,
                             "strategy": strategy, "file_acc": acc,
                             "n_files": len(res)})

    df = pd.DataFrame(rows)
    df.to_csv(out / "gating_files.csv", index=False, encoding="utf-8-sig")
    wdf = pd.DataFrame(win_rows)
    wdf.to_csv(out / "gating_windows.csv", index=False, encoding="utf-8-sig")

    lines = ["# 门控聚合实验（不确定性作为权重/门）", "",
             "## 1) 记录级聚合（文件准确率，3 种子均值）", "",
             "| 模型 | 划分 | mean | gate_linear | gate_exp | gate_sharp | top50 |",
             "|---|---|---|---|---|---|---|"]
    for (m, sp), g in df.groupby(["model", "split"]):
        vals = {s: g[g.strategy == s].file_acc.mean() for s in
                ("mean", "gate_linear", "gate_exp", "gate_sharp", "top50")}
        lines.append(f"| {m} | {sp} | " + " | ".join(f"{vals[s]:.4f}" for s in
                     ("mean", "gate_linear", "gate_exp", "gate_sharp", "top50")) + " |")

    lines += ["", "## 2) 窗口级门控平滑", "",
              "| 模型 | 划分 | 平滑前 | 平滑后 | 变化 |", "|---|---|---|---|---|"]
    for (m, sp), g in wdf.groupby(["model", "split"]):
        b, a = g.window_acc.mean(), g.window_acc_smoothed.mean()
        lines.append(f"| {m} | {sp} | {b:.4f} | {a:.4f} | {a - b:+.4f} |")
    (out / "gating_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

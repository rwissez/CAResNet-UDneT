"""Aggregate the CAResNet-UD ablation into tables, figures and a report.

Reads only files written by the training/export pipeline; never retrains and
never re-fits calibration or thresholds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import windgear  # noqa: E402,F401  (sets MPLCONFIGDIR before matplotlib)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from windgear.uncertainty.metrics import classification_metrics  # noqa: E402

CLASS_NAMES = ["healthy", "broken", "missing_tooth", "root_crack", "wear"]
MODEL_ORDER = ["caresnet", "caresnet_ud_m0_gap", "caresnet_ud_m1",
               "caresnet_ud_m2", "caresnet_ud_m3", "caresnet_ud_m4",
               "caresnet_ud_m5"]
MODEL_LABEL = {
    "caresnet": "M0 CAResNet",
    "caresnet_ud_m0_gap": "M0-gap control",
    "caresnet_ud_m1": "M1 aleatoric",
    "caresnet_ud_m2": "M2 epistemic",
    "caresnet_ud_m3": "M3 dual",
    "caresnet_ud_m4": "M4 dual+FEM(fixed)",
    "caresnet_ud_m5": "M5 dual+FEM(gate)",
}
SPLIT_LABEL = {"test": "in-domain test (cond1 35 r/s)",
               "test_ood": "cross-condition OOD (cond2 20 r/s)"}


def _discover(exp: Path) -> List[dict]:
    runs = []
    for mdir in sorted(exp.glob("caresnet*")):
        for sdir in sorted(mdir.glob("seed*")):
            mpath = sdir / "metrics.json"
            if not mpath.exists():
                continue
            metrics = json.loads(mpath.read_text(encoding="utf-8"))
            runs.append({"model": mdir.name, "seed": int(sdir.name[4:]),
                         "dir": sdir, "metrics": metrics})
    return runs


def _pred_frame(run: dict, split: str) -> Optional[pd.DataFrame]:
    name = "predictions.csv" if split == "test" else "predictions_ood.csv"
    path = run["dir"] / name
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else None


def _row(run: dict, split: str) -> Optional[dict]:
    m = run["metrics"]
    block = m.get("test" if split == "test" else "ood")
    pred = _pred_frame(run, split)
    if not block or pred is None:
        return None
    v2 = block["V2"]
    sel = block["selective"]
    y = pred["y_true"].to_numpy()
    yp = pred["pred"].to_numpy()
    cm = classification_metrics(y, yp, len(CLASS_NAMES))
    row = {
        "model": run["model"], "seed": run["seed"], "split": split,
        "n": int(len(y)),
        "accuracy": cm["accuracy"], "macro_f1": cm["macro_f1"],
        "macro_precision": float(np.mean(cm["per_class_precision"])),
        "macro_recall": float(np.mean(cm["per_class_recall"])),
        "nll": v2["nll"], "brier": v2["brier"], "ece": v2["ece"],
        "ece_adaptive": v2["ece_adaptive"], "mce": v2["mce"],
        "auroc_err": v2["auroc_err"], "auprc_err": v2["auprc_err"],
        "aurc": v2["aurc"], "risk80": v2["risk@80%"], "acc80": v2["acc@80%"],
        "mean_entropy": v2["mean_uncertainty"],
        "temperature": m.get("temperature"),
        "threshold": m["threshold"].get("threshold"),
        "calib_coverage": m["threshold"].get("calib_coverage"),
        "calib_risk": m["threshold"].get("calib_risk"),
        "risk_violation": bool(m["threshold"].get("risk_violation", False)),
        "fallback": bool(m["threshold"].get("fallback", False)),
        "coverage": sel["coverage"], "selective_risk": sel["selective_risk"],
        "selective_accuracy": sel["selective_accuracy"],
        "n_params": m.get("n_params"),
        "train_seconds": m.get("train", {}).get("train_seconds"),
        "best_epoch": m.get("train", {}).get("best_epoch"),
        "epochs_run": m.get("train", {}).get("epochs_run"),
    }
    for i, name in enumerate(CLASS_NAMES):
        row[f"precision_{name}"] = cm["per_class_precision"][i]
        row[f"recall_{name}"] = cm["per_class_recall"][i]
        row[f"f1_{name}"] = cm["per_class_f1"][i]
        row[f"n_{name}"] = cm["support"][i]
    # wear -> missing_tooth error rate, the known failure mode.
    wear = y == CLASS_NAMES.index("wear")
    row["wear_n"] = int(wear.sum())
    row["wear_to_missing_tooth"] = float(
        np.mean(yp[wear] == CLASS_NAMES.index("missing_tooth")) if wear.any() else np.nan
    )
    row["wear_recall"] = float(np.mean(yp[wear] == CLASS_NAMES.index("wear")) if wear.any() else np.nan)
    missing = y == CLASS_NAMES.index("missing_tooth")
    row["missing_recall"] = float(
        np.mean(yp[missing] == CLASS_NAMES.index("missing_tooth")) if missing.any() else np.nan
    )
    row["missing_to_wear"] = float(
        np.mean(yp[missing] == CLASS_NAMES.index("wear")) if missing.any() else np.nan
    )
    broken = y == CLASS_NAMES.index("broken")
    row["broken_to_wear"] = float(
        np.mean(yp[broken] == CLASS_NAMES.index("wear")) if broken.any() else np.nan
    )
    return row


def _ms(sub: pd.DataFrame, col: str) -> str:
    vals = sub[col].dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}"


def _table(df: pd.DataFrame, cols: List[str], path: Path, title: str) -> None:
    lines = [f"### {title}", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_stats(exports: Path, seeds: List[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats_rows, closure_rows = [], []
    for seed in seeds:
        for split in ("test", "test_ood"):
            base = None
            for name in (f"m5_seed{seed}_{split}", f"m5_{split}"):
                candidate = exports / name
                if candidate.with_suffix(".npz").exists():
                    base = candidate
                    break
            if base is None:
                continue
            npz_path = base.with_suffix(".npz")
            with np.load(npz_path) as z:
                arrays = {k: z[k] for k in z.files}
            ua = arrays["aleatoric_uncertainty"]
            ue = arrays["epistemic_uncertainty"]
            ut = arrays["total_uncertainty"]
            gate = arrays["gate_weight"]
            pred = arrays["logits_final"].argmax(axis=1)
            correct = (pred == arrays["true_label"]).astype(bool)
            finite = all(np.isfinite(v).all() for k, v in arrays.items()
                         if np.issubdtype(v.dtype, np.number))
            gap = np.abs(ua + ue - ut)
            closure_rows.append({
                "seed": seed, "split": split, "n": len(ua),
                "finite": bool(finite),
                "closure_max_abs": float(gap.max()),
                "closure_mean_abs": float(gap.mean()),
                "ua_mean": float(ua.mean()), "ue_mean": float(ue.mean()),
                "ut_mean": float(ut.mean()),
                "gate_mean": float(gate.mean()), "gate_median": float(np.median(gate)),
            })
            for group, mask in (("correct", correct), ("wrong", ~correct)):
                if not mask.any():
                    continue
                stats_rows.append({
                    "seed": seed, "split": split, "group": group,
                    "n": int(mask.sum()),
                    "ua_mean": float(ua[mask].mean()), "ua_median": float(np.median(ua[mask])),
                    "ue_mean": float(ue[mask].mean()), "ue_median": float(np.median(ue[mask])),
                    "ut_mean": float(ut[mask].mean()), "ut_median": float(np.median(ut[mask])),
                    "gate_mean": float(gate[mask].mean()), "gate_median": float(np.median(gate[mask])),
                })
            stats_rows.append({
                "seed": seed, "split": split, "group": "all",
                "n": len(ua),
                "ua_mean": float(ua.mean()), "ua_median": float(np.median(ua)),
                "ue_mean": float(ue.mean()), "ue_median": float(np.median(ue)),
                "ut_mean": float(ut.mean()), "ut_median": float(np.median(ut)),
                "gate_mean": float(gate.mean()), "gate_median": float(np.median(gate)),
            })
            for q in (5, 25, 50, 75, 95):
                closure_rows[-1][f"gate_p{q}"] = float(np.percentile(gate, q))
            closure_rows[-1]["gate_min"] = float(gate.min())
            closure_rows[-1]["gate_max"] = float(gate.max())
            closure_rows[-1]["gate_std"] = float(gate.std())
    return pd.DataFrame(stats_rows), pd.DataFrame(closure_rows)


def _uncertainty_by_model(exp: Path, seed: int, device: str) -> pd.DataFrame:
    """Mean U_A/U_E/total per UD variant on the in-domain test split."""
    import torch
    from windgear.config import resolve_device
    from windgear.data.dataset import build_datasets, make_loader
    from windgear.models.caresnet_ud import CAResNetUD
    from windgear.train import load_model_from_checkpoint

    rows = []
    dev = resolve_device(device)
    datasets = None
    for model in MODEL_ORDER[2:]:  # M1..M5
        ckpt = exp / model / f"seed{seed}" / "best.pt"
        if not ckpt.exists():
            continue
        net, ckpt_obj = load_model_from_checkpoint(ckpt, dev)
        if not isinstance(net, CAResNetUD):
            continue
        cfg = ckpt_obj["cfg"]
        if datasets is None:
            datasets = build_datasets(cfg, run_quality=False)
        ds = datasets["test"]
        if net.variant == "m5":
            mc, ale = 20, 8
        else:
            mc, ale = 20, 8
        ua, ue, ut = [], [], []
        with torch.no_grad():
            for x, _ in make_loader(ds, int(cfg["eval"]["batch_size"]), False, 0):
                out = net.forward_with_uncertainty(
                    x.to(dev), mc_samples=mc, aleatoric_samples=ale)
                ua.append(out["aleatoric_uncertainty"].float().cpu())
                ue.append(out["epistemic_uncertainty"].float().cpu())
                ut.append(out["total_uncertainty"].float().cpu())
        ua = torch.cat(ua).numpy(); ue = torch.cat(ue).numpy(); ut = torch.cat(ut).numpy()
        rows.append({
            "model": model, "seed": seed, "n": len(ua),
            "ua_mean": float(ua.mean()), "ue_mean": float(ue.mean()),
            "ut_mean": float(ut.mean()),
            "ua_share": float(ua.mean() / max(ut.mean(), 1e-9)),
            "ue_share": float(ue.mean() / max(ut.mean(), 1e-9)),
            "closure_max_abs": float(np.abs(ua + ue - ut).max()),
            "ua_std": float(ua.std()), "ue_std": float(ue.std()),
        })
    return pd.DataFrame(rows)


def _plots(df: pd.DataFrame, stats: pd.DataFrame, closure: pd.DataFrame,
           exp: Path, exports: Path, seeds: List[int], out: Path) -> None:
    test = df[df["split"] == "test"]
    models = [m for m in MODEL_ORDER if m in set(test["model"])]
    colors = ["#4C78A8", "#9ecae1", "#E45756", "#F58518", "#54A24B", "#B279A2", "#8172B3"]
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
               ("aurc", "AURC (lower better)"), ("ece", "ECE (lower better)")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), dpi=150)
    for ax, (col, label) in zip(axes.ravel(), metrics):
        means = [test[test["model"] == m][col].mean() for m in models]
        stds = [test[test["model"] == m][col].std(ddof=1) for m in models]
        ax.bar(range(len(models)), means, yerr=stds, capsize=3,
               color=[colors[i % len(colors)] for i in range(len(models))])
        ax.set_xticks(range(len(models))
                      )
        ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in models], rotation=25,
                           ha="right", fontsize=7)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("CAResNet-UD 5-class ablation (mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(out / "fig_ablation.png")
    plt.close(fig)

    # Risk-coverage curves (seed 0) from per-window predictions.
    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=150)
    show = ["caresnet", "caresnet_ud_m3", "caresnet_ud_m4", "caresnet_ud_m5"]
    for i, model in enumerate(show):
        d = test[(test["model"] == model) & (test["seed"] == seeds[0])]
        if d.empty:
            continue
        pred = pd.read_csv(exp / model / f"seed{seeds[0]}" / "predictions.csv",
                           encoding="utf-8-sig")
        from windgear.uncertainty.metrics import risk_coverage_curve
        cov, risk = risk_coverage_curve(pred["entropy"].to_numpy(),
                                        pred["correct"].to_numpy())
        ax.plot(cov, risk, label=f"{MODEL_LABEL.get(model, model)} "
                                   f"(AURC={d['aurc'].iloc[0]:.4f})",
                color=colors[i])
    base = 1.0 - float(test[(test["model"] == "caresnet_ud_m5") &
                            (test["seed"] == seeds[0])]["accuracy"].iloc[0])
    ax.axhline(base, ls=":", color="gray", label=f"all-sample risk={base:.3f}")
    ax.set_xlabel("Coverage"); ax.set_ylabel("Selective risk")
    ax.set_xlim(0, 1); ax.set_title("Risk-coverage (in-domain test, seed 0)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_risk_coverage.png")
    plt.close(fig)

    # M4 vs M5 paired seeds.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=150)
    for ax, col, label in ((axes[0], "accuracy", "Accuracy"),
                           (axes[1], "aurc", "AURC")):
        for model, color in (("caresnet_ud_m4", "#F58518"), ("caresnet_ud_m5", "#4C78A8")):
            vals = [test[(test["model"] == model) & (test["seed"] == s)][col].mean()
                    for s in seeds]
            ax.plot(seeds, vals, "o-", label=MODEL_LABEL[model], color=color)
        ax.set_xlabel("Seed"); ax.set_title(label); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("M4 (fixed gate) vs M5 (uncertainty gate) — paired by seed")
    fig.tight_layout()
    fig.savefig(out / "fig_m4_vs_m5.png")
    plt.close(fig)

    # M5 uncertainty distributions, seed 0.
    for split, tag in (("test", "in-domain"), ("test_ood", "cross-condition")):
        base = exports / f"m5_seed{seeds[0]}_{split}"
        npz = base.with_suffix(".npz")
        if not npz.exists():
            continue
        with np.load(npz) as z:
            ua, ue = z["aleatoric_uncertainty"], z["epistemic_uncertainty"]
            gate = z["gate_weight"]
            pred = z["logits_final"].argmax(1)
            corr = pred == z["true_label"]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), dpi=150)
        for ax, vals, title in ((axes[0], ua, "Aleatoric U_A"),
                                (axes[1], ue, "Epistemic U_E")):
            ax.boxplot([vals[corr], vals[~corr]], tick_labels=["correct", "wrong"],
                       showfliers=False)
            ax.set_title(f"{title} ({tag})")
            ax.set_ylabel("nats")
        axes[2].hist(gate, bins=30, color="#4C78A8", alpha=0.85)
        axes[2].set_title(f"Gate weight ({tag})")
        axes[2].set_xlabel("gate = H(p)/ln(5)")
        fig.tight_layout()
        fig.savefig(out / f"fig_m5_uncertainty_{split}.png")
        plt.close(fig)

    # Wear -> missing_tooth confusion (seed 0, M5).
    d = test[test["model"] == "caresnet_ud_m5"]
    if not d.empty:
        pred = pd.read_csv(exp / "caresnet_ud_m5" / f"seed{seeds[0]}" / "predictions.csv",
                           encoding="utf-8-sig")
        cm = classification_metrics(pred["y_true"].to_numpy(), pred["pred"].to_numpy(), 5)["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
        im = ax.imshow(cm, cmap="Blues")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title("M5 confusion matrix (in-domain test, seed 0)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / "fig_m5_confusion.png")
        plt.close(fig)


def _report(df: pd.DataFrame, means: pd.DataFrame, stats: pd.DataFrame,
            closure: pd.DataFrame, unc: pd.DataFrame, out: Path) -> None:
    lines = ["# CAResNet-UD 五分类真实数据消融汇总", "",
             "> 本文件由 `scripts/analyze_ud_results.py` 从训练产生的 "
             "`metrics.json` / `predictions*.csv` / M5 `.npz` 自动汇总；"
             "未在 test/test_ood 上重新拟合温度或阈值。", ""]
    def sd(r, key):
        v = r.get(key)
        return 0.0 if pd.isna(v) else float(v)

    lines += ["## 1. 多种子主表（test：同工况、35 r/s 留出）", "",
              "| 模型 | Accuracy | Macro-F1 | ECE | NLL | AURC | AUROC(err) | 覆盖率 | 接受集风险 | risk_violation | T |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for model in [m for m in MODEL_ORDER if m in set(means["model"])]:
        sub = means[(means["model"] == model) & (means["split"] == "test")]
        if sub.empty:
            continue
        r = sub.iloc[0]
        mdf = df[(df["model"] == model) & (df["split"] == "test")]
        lines.append(
            f"| {MODEL_LABEL.get(model, model)} | {r['accuracy_mean']:.4f}±{sd(r, 'accuracy_std'):.4f} | "
            f"{r['macro_f1_mean']:.4f}±{sd(r, 'macro_f1_std'):.4f} | "
            f"{r['ece_mean']:.4f}±{sd(r, 'ece_std'):.4f} | "
            f"{r['nll_mean']:.4f}±{sd(r, 'nll_std'):.4f} | "
            f"{r['aurc_mean']:.4f}±{sd(r, 'aurc_std'):.4f} | "
            f"{r['auroc_err_mean']:.4f}±{sd(r, 'auroc_err_std'):.4f} | "
            f"{r['coverage_mean']*100:.1f}% | {r['selective_risk_mean']:.4f} | "
            f"{int(mdf['risk_violation'].sum())}/{len(mdf)} | {r['temperature_mean']:.3f} |"
        )

    lines += ["", "## 2. 跨工况 OOD（test_ood：condition-2, 20 r/s）", "",
              "| 模型 | Accuracy | Macro-F1 | ECE | AURC | 覆盖率 | 接受集风险 | risk_violation |",
              "|---|---|---|---|---|---|---|---|"]
    for model in [m for m in MODEL_ORDER if m in set(means["model"])]:
        sub = means[(means["model"] == model) & (means["split"] == "test_ood")]
        if sub.empty:
            continue
        r = sub.iloc[0]
        mdf = df[(df["model"] == model) & (df["split"] == "test")]
        lines.append(
            f"| {MODEL_LABEL.get(model, model)} | {r['accuracy_mean']:.4f}±{r['accuracy_std']:.4f} | "
            f"{r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} | "
            f"{r['ece_mean']:.4f}±{r['ece_std']:.4f} | "
            f"{r['aurc_mean']:.4f}±{r['aurc_std']:.4f} | "
            f"{r['coverage_mean']*100:.1f}% | {r['selective_risk_mean']:.4f} | "
            f"{int(mdf['risk_violation'].sum())}/{len(mdf)} |"
        )

    lines += ["", "## 2.1 阈值与风险约束", "",
              "| 模型 | 阈值 | calib 覆盖 | calib 风险 | risk_violation | fallback |",
              "|---|---|---|---|---|---|"]
    for model in [m for m in MODEL_ORDER if m in set(df["model"])]:
        sub = df[(df["model"] == model) & (df["split"] == "test")]
        if sub.empty:
            continue
        lines.append(
            f"| {MODEL_LABEL.get(model, model)} | {sub['threshold'].mean():.4f} | "
            f"{sub['calib_coverage'].mean()*100:.1f}% | {sub['calib_risk'].mean():.4f} | "
            f"{int(sub['risk_violation'].sum())}/{len(sub)} | "
            f"{int(sub['fallback'].sum())}/{len(sub)} |"
        )

    lines += ["", "## 3. 每类指标（M5, seed0, test）", "",
              "| 类别 | Precision | Recall | F1 | n |", "|---|---|---|---|---|"]
    m5 = df[(df["model"] == "caresnet_ud_m5") & (df["split"] == "test")]
    if not m5.empty:
        r = m5.iloc[0]
        for name in CLASS_NAMES:
            lines.append(f"| {name} | {r[f'precision_{name}']:.3f} | "
                         f"{r[f'recall_{name}']:.3f} | {r[f'f1_{name}']:.3f} | "
                         f"{int(r[f'n_{name}'])} |")

    lines += ["", "### 3.1 M5 每类指标（三种子均值 ± 标准差）", "",
              "| 类别 | Precision | Recall | F1 |", "|---|---|---|---|"]
    for name in CLASS_NAMES:
        sub = df[(df["model"] == "caresnet_ud_m5") & (df["split"] == "test")]
        if sub.empty:
            continue
        lines.append(
            f"| {name} | {sub[f'precision_{name}'].mean():.3f}±{sub[f'precision_{name}'].std(ddof=1):.3f} | "
            f"{sub[f'recall_{name}'].mean():.3f}±{sub[f'recall_{name}'].std(ddof=1):.3f} | "
            f"{sub[f'f1_{name}'].mean():.3f}±{sub[f'f1_{name}'].std(ddof=1):.3f} |"
        )

    lines += ["", "### 3.2 wear / missing_tooth 混淆（三种子均值 ± 标准差）", "",
              "| 模型 | wear→missing | wear recall | missing→wear | broken→wear |",
              "|---|---|---|---|---|"]
    for model in [m for m in MODEL_ORDER if m in set(df["model"])]:
        sub = df[(df["model"] == model) & (df["split"] == "test")]
        if sub.empty:
            continue
        lines.append(
            f"| {MODEL_LABEL.get(model, model)} | {sub['wear_to_missing_tooth'].mean():.3f} | "
            f"{sub['wear_recall'].mean():.3f}±{sub['wear_recall'].std(ddof=1):.3f} | "
            f"{sub['missing_to_wear'].mean():.3f}±{sub['missing_to_wear'].std(ddof=1):.3f} | "
            f"{sub['broken_to_wear'].mean():.3f}±{sub['broken_to_wear'].std(ddof=1):.3f} |"
        )

    lines += ["", "## 4. M4 vs M5（按 seed 配对）", "",
              "| 指标 | M4 | M5 | M5-M4 |", "|---|---|---|---|"]
    for col in ("accuracy", "macro_f1", "aurc", "ece", "coverage", "selective_risk"):
        d4 = df[(df["model"] == "caresnet_ud_m4") & (df["split"] == "test")].set_index("seed")[col]
        d5 = df[(df["model"] == "caresnet_ud_m5") & (df["split"] == "test")].set_index("seed")[col]
        common = d4.index.intersection(d5.index)
        if len(common) == 0:
            continue
        delta = (d5.loc[common] - d4.loc[common])
        lines.append(f"| {col} | {d4.loc[common].mean():.4f} | {d5.loc[common].mean():.4f} | "
                     f"{delta.mean():.4f} ± {delta.std(ddof=1) if len(delta)>1 else 0:.4f} |")

    lines += ["", "## 5. M5 不确定性分解与门控", ""]
    if len(closure):
        lines += ["| seed | split | n | U_A mean | U_E mean | U_total mean | closure max | gate mean | gate P5-P95 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in closure.iterrows():
            lines.append(f"| {int(r['seed'])} | {r['split']} | {int(r['n'])} | {r['ua_mean']:.4f} | "
                         f"{r['ue_mean']:.4f} | {r['ut_mean']:.4f} | "
                         f"{r['closure_max_abs']:.2e} | {r['gate_mean']:.3f} | "
                         f"{r['gate_p5']:.2f}-{r['gate_p95']:.2f} |")
    if len(stats):
        lines += ["", "正确/错误样本分布（三种子合并）：", "",
                  "| split | group | U_A | U_E | U_total | gate |", "|---|---|---|---|---|---|"]
        for (split, group), sub in stats.groupby(["split", "group"]):
            lines.append(f"| {split} | {group} | {sub['ua_mean'].mean():.4f} | "
                         f"{sub['ue_mean'].mean():.4f} | {sub['ut_mean'].mean():.4f} | "
                         f"{sub['gate_mean'].mean():.3f} |")
    if len(unc):
        lines += ["", "M1–M5 平均不确定性（seed0, in-domain test）：", "",
                  "| 模型 | U_A | U_E | U_total | U_A share | closure max |",
                  "|---|---|---|---|---|---|"]
        for _, r in unc.iterrows():
            lines.append(f"| {MODEL_LABEL.get(r['model'], r['model'])} | {r['ua_mean']:.4f} | "
                         f"{r['ue_mean']:.4f} | {r['ut_mean']:.4f} | "
                         f"{r['ua_share']*100:.1f}% | {r['closure_max_abs']:.2e} |")

    lines += ["", "## 6. 已知问题与判读", "",
              "- **不能把校准后置信度称为绝对正确概率**：温度缩放只改善校准统计量，"
              "不改变 argmax，也不保证单样本正确。",
              "- 接受率/风险阈值均在 calib 上拟合；若 `risk_violation=true`，表示目标风险"
              "在该覆盖下不可达，结果中保留最低可用覆盖而不是用近乎全拒掩盖问题。",
              "- 本数据预算为 25 个原始记录（condition-1 20/25/30/35 + condition-2 20），"
              "训练集每个类别只有 2 个文件；三种子结果只能作为真实数据 pilot，"
              "不能外推为完整 40 文件数据集的最终结论。",
              ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="outputs/wt_5class_ud")
    ap.add_argument("--exports", default="outputs/wt_5class_ud/m5_exports")
    ap.add_argument("--out", default="outputs/wt_5class_ud/analysis")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--uncertainty-models", action="store_true",
                    help="run M1-M5 forward pass to compare U_A/U_E (seed0)")
    args = ap.parse_args()
    exp = ROOT / args.exp if not Path(args.exp).is_absolute() else Path(args.exp)
    exports = ROOT / args.exports if not Path(args.exports).is_absolute() else Path(args.exports)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = _discover(exp)
    if not runs:
        raise SystemExit(f"no metrics.json under {exp}")
    rows = []
    for run in runs:
        for split in ("test", "test_ood"):
            row = _row(run, split)
            if row:
                rows.append(row)
    df = pd.DataFrame(rows)
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
    df = df.sort_values(["model", "seed", "split"]).reset_index(drop=True)
    df.to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")

    numeric = [c for c in df.columns if c not in ("model", "split")]
    means = df.groupby(["model", "split"], observed=True)[numeric].agg(["mean", "std"]).reset_index()
    means.columns = [f"{a}_{b}" if b else a for a, b in means.columns]
    means.to_csv(out / "summary_mean_std.csv", index=False, encoding="utf-8-sig")

    # Per-class seed-level means for compact reporting.
    per_class_rows = []
    for model in MODEL_ORDER:
        for name in CLASS_NAMES:
            sub = df[(df["model"] == model) & (df["split"] == "test")]
            if sub.empty:
                continue
            per_class_rows.append({
                "model": model, "class": name,
                "precision": sub[f"precision_{name}"].mean(),
                "recall": sub[f"recall_{name}"].mean(),
                "f1": sub[f"f1_{name}"].mean(),
                "n": sub[f"n_{name}"].mean(),
            })
    pd.DataFrame(per_class_rows).to_csv(out / "per_class_mean.csv", index=False,
                                        encoding="utf-8-sig")

    stats, closure = _export_stats(exports, args.seeds)
    if len(stats):
        stats.to_csv(out / "m5_uncertainty_by_group.csv", index=False, encoding="utf-8-sig")
    if len(closure):
        closure.to_csv(out / "m5_uncertainty_closure.csv", index=False, encoding="utf-8-sig")

    unc = pd.DataFrame()
    if args.uncertainty_models:
        unc = _uncertainty_by_model(exp, args.seeds[0], args.device)
        if len(unc):
            unc.to_csv(out / "uncertainty_by_model.csv", index=False, encoding="utf-8-sig")

    _plots(df, stats, closure, exp, exports, args.seeds, out)
    _report(df, means, stats, closure, unc, out)
    print(f"analysis written to {out}")
    print(df[df["split"] == "test"][["model", "seed", "accuracy", "macro_f1",
                                     "ece", "aurc", "coverage", "selective_risk"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()

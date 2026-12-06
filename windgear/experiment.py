"""多模型、多种子实验编排：训练 → 校准 → 测试 → 跨工况 → 汇总。"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from windgear.config import resolve_device, set_seed
from windgear.data.dataset import make_loader
from windgear.data.windowing import WindowedSet
from windgear.models import count_parameters
from windgear.plotting import (
    plot_confusion, plot_entropy_hist, plot_reliability, plot_risk_coverage,
    plot_training_curve, plot_model_comparison,
)
from windgear.train import load_model_from_checkpoint, train_model
from windgear.uncertainty.evaluator import (
    evaluate_split, fit_calibration, forward_logits, forward_logits_with_details,
)
from windgear.uncertainty.metrics import reliability_bins, risk_coverage_curve
from windgear.uncertainty.scores import softmax_np

logger = logging.getLogger(__name__)


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonify(obj), ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _save_predictions(ev: dict, meta: pd.DataFrame, class_names: Sequence[str],
                      path: Path, model_details: Optional[dict] = None) -> None:
    arrays = ev["arrays"]
    pred_df = pd.DataFrame({
        "y_true": arrays["y"],
        "y_true_name": [class_names[i] for i in arrays["y"]],
        "pred": arrays["pred"],
        "pred_name": [class_names[i] for i in arrays["pred"]],
        "correct": arrays["correct"],
        "msp": arrays["probs"].max(axis=1),
        "entropy": arrays["entropy"],
        "entropy_uncalibrated": arrays["uncertainty_v0"],
        "accept": arrays["accept"].astype(int),
        "decision": np.where(arrays["accept"], "accept", "review"),
    })
    for i, name in enumerate(class_names):
        pred_df[f"p_{name}"] = arrays["probs"][:, i]
    for col in ("file", "class", "condition", "speed", "group"):
        if col in meta.columns:
            pred_df[col] = meta[col].values
    for name, values in (model_details or {}).items():
        pred_df[name] = values
    pred_df.to_csv(path, index=False, encoding="utf-8-sig")


def _plots(ev: dict, logits: np.ndarray, y: np.ndarray, cfg: dict,
           out_dir: Path, suffix: str = "", title_suffix: str = "") -> None:
    rel_before = reliability_bins(softmax_np(logits, 1.0), y,
                                  bins=int(cfg["uncertainty"]["ece_bins"]))
    rel_after = reliability_bins(ev["arrays"]["probs"], y,
                                 bins=int(cfg["uncertainty"]["ece_bins"]))
    T = ev["V2"]["temperature"]
    plot_reliability({"V0 raw softmax": rel_before, f"V1 temperature T={T:.2f}": rel_after},
                     out_dir / f"fig_reliability{suffix}.png",
                     title=f"Reliability diagram{title_suffix}")

    cov0, risk0 = risk_coverage_curve(ev["arrays"]["uncertainty_v0"], ev["arrays"]["correct"])
    cov2, risk2 = risk_coverage_curve(ev["arrays"]["entropy"], ev["arrays"]["correct"])
    plot_risk_coverage({"V0 (raw entropy)": (cov0, risk0),
                        "V2 (calibrated entropy)": (cov2, risk2)},
                       out_dir / f"fig_risk_coverage{suffix}.png",
                       baseline=1.0 - float(ev["arrays"]["correct"].mean()),
                       title=f"Risk-coverage{title_suffix}")
    np.savez(out_dir / f"curves{suffix}.npz", cov_v0=cov0, risk_v0=risk0,
             cov_v2=cov2, risk_v2=risk2)

    correct = ev["arrays"]["correct"]
    plot_entropy_hist(ev["arrays"]["entropy"][correct == 1],
                      ev["arrays"]["entropy"][correct == 0],
                      out_dir / f"fig_entropy{suffix}.png")
    plot_confusion(ev["confusion"], cfg["data"]["class_names"],
                   out_dir / f"fig_confusion{suffix}.png",
                   title=f"Confusion matrix{title_suffix}")


def _metrics_to_row(m: dict) -> dict:
    """把 metrics.json 的内容压成一行汇总（训练与离线聚合共用）。"""
    t, o = m["test"], m.get("ood")
    row = {
        "model": m["model"],
        "seed": m["seed"],
        "n_params": m.get("n_params", np.nan),
        "temperature": m.get("temperature", np.nan),
        "accuracy": t["V2"]["accuracy"],
        "macro_f1": t["V2"]["macro_f1"],
        "ece_before": t["V0"]["ece"],
        "ece_after": t["V2"]["ece"],
        "nll_before": t["V0"]["nll"],
        "nll_after": t["V2"]["nll"],
        "brier_before": t["V0"]["brier"],
        "brier_after": t["V2"]["brier"],
        "auroc_err": t["V2"]["auroc_err"],
        "auprc_err": t["V2"]["auprc_err"],
        "aurc_v0": t["V0"]["aurc"],
        "aurc": t["V2"]["aurc"],
        "risk@80": t["V2"]["risk@80%"],
        "acc@80": t["V2"]["acc@80%"],
        "selective_coverage": t["selective"]["coverage"],
        "selective_risk": t["selective"]["selective_risk"],
        "selective_accuracy": t["selective"]["selective_accuracy"],
        "threshold": m["threshold"]["threshold"],
        "mean_entropy": t["V2"]["mean_uncertainty"],
        "train_seconds": m.get("train", {}).get("train_seconds", np.nan),
        "best_epoch": m.get("train", {}).get("best_epoch", np.nan),
    }
    if o:
        row.update({
            "ood_accuracy": o["V2"]["accuracy"],
            "ood_macro_f1": o["V2"]["macro_f1"],
            "ood_ece_before": o["V0"]["ece"],
            "ood_ece_after": o["V2"]["ece"],
            "ood_aurc": o["V2"]["aurc"],
            "ood_auroc_err": o["V2"]["auroc_err"],
            "ood_selective_coverage": o["selective"]["coverage"],
            "ood_selective_risk": o["selective"]["selective_risk"],
            "ood_mean_entropy": o["V2"]["mean_uncertainty"],
        })
    return row


def run_single(model_name: str, seed: int, cfg: dict, datasets: Dict[str, WindowedSet],
               out_dir: Path, device: torch.device, retrain: bool = True,
               force_retrain: bool = False) -> dict:
    """训练 + 评估一个 (model, seed)，返回汇总行。

    Resume contract: a directory with both ``best.pt`` and ``metrics.json`` is
    complete and is reused as-is.  If training finished but evaluation was
    interrupted, the checkpoint/history are reused and only calibration and
    evaluation are rerun.  ``force_retrain=True`` is the explicit opt-in to
    overwrite an existing run.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    ckpt_path = out_dir / "best.pt"
    metrics_path = out_dir / "metrics.json"

    if metrics_path.exists() and ckpt_path.exists() and not force_retrain:
        logger.info("已完成，复用指标与权重: %s", out_dir)
        return _metrics_to_row(json.loads(metrics_path.read_text(encoding="utf-8")))

    train_done = ckpt_path.exists() and (out_dir / "history.csv").exists()
    if force_retrain or not train_done:
        if not retrain and not force_retrain:
            raise FileNotFoundError(
                f"--no-retrain 但缺少可用权重: {ckpt_path}"
            )
        result = train_model(model_name, datasets["train"], datasets["calib"],
                             cfg, device, out_dir, seed=seed)
        train_info = result.to_dict()
        plot_training_curve(result.history, out_dir / "fig_training.png")
    else:
        logger.info("复用已有权重（断点续跑）%s", ckpt_path)
        info_path = out_dir / "train_info.json"
        train_info = (json.loads(info_path.read_text(encoding="utf-8"))
                      if info_path.exists() else {})
        if not (out_dir / "fig_training.png").exists():
            history_path = out_dir / "history.csv"
            if history_path.exists():
                import pandas as _pd
                plot_training_curve(
                    _pd.read_csv(history_path).to_dict("records"),
                    out_dir / "fig_training.png",
                )

    model, ckpt = load_model_from_checkpoint(ckpt_path, device)
    bs = int(cfg["eval"]["batch_size"])
    nw = int(cfg["eval"]["num_workers"])

    if hasattr(model, "forward_with_details"):
        cal_logits, cal_y, _ = forward_logits_with_details(
            model, make_loader(datasets["calib"], bs, False, nw), device)
        test_logits, test_y, test_details = forward_logits_with_details(
            model, make_loader(datasets["test"], bs, False, nw), device)
    else:
        cal_logits, cal_y = forward_logits(
            model, make_loader(datasets["calib"], bs, False, nw), device)
        test_logits, test_y = forward_logits(
            model, make_loader(datasets["test"], bs, False, nw), device)
        test_details = {}

    ctx = fit_calibration(cal_logits, cal_y, cfg)
    ev = evaluate_split(test_logits, test_y, cfg, ctx)
    T = ctx["temperature"]
    names = cfg["data"]["class_names"]

    _save_predictions(ev, datasets["test"].meta.reset_index(drop=True), names,
                      out_dir / "predictions.csv", test_details)
    _plots(ev, test_logits, test_y, cfg, out_dir)

    ood = None
    if "test_ood" in datasets:
        if hasattr(model, "forward_with_details"):
            ood_logits, ood_y, ood_details = forward_logits_with_details(
                model, make_loader(datasets["test_ood"], bs, False, nw), device)
        else:
            ood_logits, ood_y = forward_logits(
                model, make_loader(datasets["test_ood"], bs, False, nw), device)
            ood_details = {}
        ood = evaluate_split(ood_logits, ood_y, cfg, ctx)
        _save_predictions(ood, datasets["test_ood"].meta.reset_index(drop=True), names,
                          out_dir / "predictions_ood.csv", ood_details)
        _plots(ood, ood_logits, ood_y, cfg, out_dir, suffix="_ood",
               title_suffix=" (cross-condition)")

    metrics = {
        "model": model_name,
        "seed": seed,
        "temperature": T,
        "calibration": ctx["calibration"],
        "threshold": ctx["threshold"],
        "test": {"V0": ev["V0"], "V2": ev["V2"], "selective": ev["selective"],
                 "per_class": ev["per_class"]},
        "ood": ({"V0": ood["V0"], "V2": ood["V2"], "selective": ood["selective"],
                 "per_class": ood["per_class"]} if ood else None),
        "n_params": int(count_parameters(model)),
        "train": train_info,
    }
    _save_json(metrics, out_dir / "metrics.json")

    row = _metrics_to_row(metrics)

    logger.info(
        "%s seed=%d | acc=%.4f | ECE %.4f->%.4f | AURC %.4f | 接受 %.0f%% 风险 %.3f%s",
        model_name, seed, row["accuracy"], row["ece_before"], row["ece_after"],
        row["aurc"], row["selective_coverage"] * 100, row["selective_risk"],
        f" | 跨工况 acc={row['ood_accuracy']:.4f}" if ood else "",
    )
    return row


def run_experiment(cfg: dict, models: Sequence[str], seeds: Sequence[int],
                   out_root: str | Path, device: str = "auto",
                   exp_name: str = "exp", retrain: bool = True,
                   datasets: Optional[Dict[str, WindowedSet]] = None,
                   force_retrain: bool = False) -> pd.DataFrame:
    from windgear.data.dataset import build_datasets

    device_t = resolve_device(device)
    out_root = Path(out_root)
    exp_dir = out_root / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    _save_json(cfg, exp_dir / "config.json")

    if datasets is None:
        datasets = build_datasets(cfg)

    rows = []
    for model_name in models:
        for seed in seeds:
            run_dir = exp_dir / model_name / f"seed{seed}"
            rows.append(run_single(model_name, seed, cfg, datasets, run_dir,
                                   device_t, retrain=retrain,
                                   force_retrain=force_retrain))

    df = pd.DataFrame(rows)
    # 支持分批跑：多次运行同一实验时合并已有结果
    summary_path = exp_dir / "summary.csv"
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(subset=["model", "seed"], keep="last")
    df = df.sort_values(["model", "seed"]).reset_index(drop=True)
    _finalize(exp_dir, df)
    return df


def aggregate_experiment(exp_dir: str | Path) -> pd.DataFrame:
    """从各 seed 的 metrics.json 重建汇总（不重新训练）。"""
    exp_dir = Path(exp_dir)
    rows = []
    for mfile in sorted(exp_dir.glob("*/seed*/metrics.json")):
        m = json.loads(mfile.read_text(encoding="utf-8"))
        rows.append(_metrics_to_row(m))
    if not rows:
        raise FileNotFoundError(f"{exp_dir} 下没有找到 metrics.json")
    df = pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)
    _finalize(exp_dir, df)
    return df


def _finalize(exp_dir: Path, df: pd.DataFrame) -> None:
    df.to_csv(exp_dir / "summary.csv", index=False, encoding="utf-8-sig")
    num_cols = [c for c in df.columns if c not in ("model", "seed")]
    agg = df.groupby("model")[num_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(exp_dir / "summary_mean_std.csv", index=False,
                             encoding="utf-8-sig")

    comp_rows = []
    for model_name, sub in df.groupby("model"):
        comp_rows.append({
            "model": model_name,
            "ece_before": sub["ece_before"].mean(),
            "ece_after": sub["ece_after"].mean(),
            "aurc": sub["aurc"].mean(),
            "accuracy": sub["accuracy"].mean(),
        })
    plot_model_comparison(comp_rows, exp_dir / "fig_model_comparison.png",
                          metrics=("ece", "aurc", "accuracy"))
    _write_markdown(df, exp_dir / "summary.md")
    logger.info("实验完成，结果写入 %s", exp_dir)


def _write_markdown(df: pd.DataFrame, path: Path) -> None:
    lines = ["# 实验结果汇总（自动生成）", ""]
    show = ["model", "seed", "accuracy", "macro_f1", "ece_before", "ece_after",
            "nll_after", "brier_after", "auroc_err", "aurc", "risk@80",
            "selective_coverage", "selective_risk", "temperature"]
    if "ood_accuracy" in df.columns:
        show += ["ood_accuracy", "ood_ece_after", "ood_aurc"]
    show = [c for c in show if c in df.columns]
    lines.append("| " + " | ".join(show) + " |")
    lines.append("|" + "|".join(["---"] * len(show)) + "|")
    for _, r in df.iterrows():
        vals = []
        for c in show:
            v = r[c]
            vals.append(f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(vals) + " |")

    lines += ["", "## 按模型汇总（均值 ± 标准差）", "",
              "| 模型 | Accuracy | Macro-F1 | ECE(before) | ECE(after) | AURC | AUROC(err) | 80%覆盖风险 |",
              "|---|---|---|---|---|---|---|---|"]
    for model, sub in df.groupby("model"):
        def ms(col):
            return f"{sub[col].mean():.4f} ± {sub[col].std(ddof=0):.4f}"
        lines.append(f"| {model} | {ms('accuracy')} | {ms('macro_f1')} | {ms('ece_before')} | "
                     f"{ms('ece_after')} | {ms('aurc')} | {ms('auroc_err')} | {ms('risk@80')} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

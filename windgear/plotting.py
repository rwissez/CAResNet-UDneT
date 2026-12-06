"""实验图表。所有函数只依赖 matplotlib，输出 PNG。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def plot_reliability(rels: Dict[str, Dict[str, np.ndarray]], path: str | Path,
                     title: str = "Reliability diagram") -> None:
    """rels: {label: reliability_bins(...) 的结果}"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    colors = ["#4C78A8", "#E45756", "#54A24B", "#F58518"]
    for (label, bins), color in zip(rels.items(), colors):
        ax.plot(bins["conf"], bins["acc"], "o-", color=color, ms=4, lw=1.2,
                label=f"{label} (ECE={_ece(bins):.3f})")
    ax.set_xlabel("Predicted probability (max softmax)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _ece(bins: Dict[str, np.ndarray]) -> float:
    return float(np.sum(bins["weight"] * np.abs(bins["conf"] - bins["acc"])))


def plot_risk_coverage(curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
                       path: str | Path, baseline: Optional[float] = None,
                       title: str = "Risk-coverage") -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    colors = ["#E45756", "#4C78A8", "#54A24B", "#F58518", "#B279A2"]
    for (label, (cov, risk)), color in zip(curves.items(), colors):
        ax.plot(cov, risk, color=color, lw=1.6, label=f"{label} (AURC={np.mean(risk):.4f})")
    if baseline is not None:
        ax.axhline(baseline, color="gray", ls=":", lw=1, label=f"all-sample risk={baseline:.3f}")
    ax.set_xlabel("Coverage (auto-accepted fraction)")
    ax.set_ylabel("Selective risk (1 - accuracy)")
    ax.set_xlim(0, 1)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_entropy_hist(entropy_correct: np.ndarray, entropy_wrong: np.ndarray,
                      path: str | Path, bins: int = 30) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    lo = 0.0
    hi = float(max(np.max(entropy_correct, initial=0), np.max(entropy_wrong, initial=0)))
    edges = np.linspace(lo, max(hi, 1e-6), bins + 1)
    if len(entropy_correct):
        ax.hist(entropy_correct, bins=edges, alpha=0.65, color="#4C78A8",
                label=f"correct (n={len(entropy_correct)})", density=True)
    if len(entropy_wrong):
        ax.hist(entropy_wrong, bins=edges, alpha=0.65, color="#E45756",
                label=f"wrong (n={len(entropy_wrong)})", density=True)
    ax.set_xlabel("Predictive entropy (nats)")
    ax.set_ylabel("Density")
    ax.set_title("Uncertainty distribution")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, class_names: Sequence[str], path: str | Path,
                   title: str = "Confusion matrix (normalized)") -> None:
    plt = _plt()
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_training_curve(history: Sequence[dict], path: str | Path) -> None:
    plt = _plt()
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(5.2, 3.2))
    ax1.plot(epochs, [h["train_loss"] for h in history], color="#4C78A8", label="train loss")
    ax1.plot(epochs, [h["val_loss"] for h in history], color="#E45756", label="val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_accuracy"] for h in history], color="#54A24B", ls="--",
             label="val acc")
    ax2.set_ylabel("Val accuracy")
    ax2.grid(False)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], fontsize=7)
    ax1.set_title("Training curve")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_training_progress(history: Sequence[dict], path: str | Path) -> None:
    """Render a partial, multi-panel training dashboard after each epoch."""
    if not history:
        return
    plt = _plt()
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.5))

    loss_series = (
        ("train_loss", "total", "#4C78A8", "-"),
        ("train_classification_loss", "classification", "#F58518", "-"),
        ("train_reconstruction_nll", "reconstruction NLL", "#E45756", "-"),
        ("train_time_loss", "time L1", "#54A24B", "--"),
        ("train_spectral_loss", "spectral", "#B279A2", "--"),
        ("val_loss", "validation CE", "#777777", ":"),
    )
    for key, label, color, style in loss_series:
        if any(key in h for h in history):
            axes[0].plot(epochs, [h.get(key, np.nan) for h in history],
                         label=label, color=color, ls=style, lw=1.5,
                         marker="o", ms=3)
    axes[0].set_title("Loss and reconstruction objectives")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=7)

    metric_series = (
        ("train_accuracy", "train accuracy", "#4C78A8"),
        ("val_accuracy", "validation accuracy", "#54A24B"),
        ("val_macro_f1", "validation macro-F1", "#E45756"),
    )
    for key, label, color in metric_series:
        axes[1].plot(epochs, [h.get(key, np.nan) for h in history],
                     label=label, color=color, lw=1.5, marker="o", ms=3)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Classification metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend(fontsize=7)

    axes[2].plot(epochs, [h.get("lr", np.nan) for h in history],
                 color="#4C78A8", lw=1.5, marker="o", ms=3)
    axes[2].set_title("Learning rate")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    fig.suptitle(f"Live training progress - epoch {epochs[-1]}", fontsize=11)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp{path.suffix}")
    fig.savefig(temporary)
    plt.close(fig)
    temporary.replace(path)


def plot_model_comparison(rows: Sequence[dict], path: str | Path,
                          metrics: Sequence[str] = ("ece", "aurc", "accuracy")) -> None:
    """rows: [{'model':..., 'ECE before':..., 'ECE after':...}, ...]"""
    plt = _plt()
    models = [r["model"] for r in rows]
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 3.2))
    if len(metrics) == 1:
        axes = [axes]
    colors = ["#9ecae1", "#4C78A8", "#E45756"]
    for ax, metric in zip(axes, metrics):
        series = [k for k in rows[0].keys() if k != "model" and k.startswith(metric)]
        width = 0.8 / max(len(series), 1)
        for i, key in enumerate(series):
            vals = [r.get(key, np.nan) for r in rows]
            ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=key,
                   color=colors[i % len(colors)])
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, fontsize=7)
        ax.set_title(metric.upper())
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

"""Reusable stage policies and training utilities for experiment 003."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm

from windgear.models.udnet_losses import udnet_caresnet_loss
from windgear.uncertainty.metrics import classification_metrics


_RECONSTRUCTION_PREFIXES = (
    "input_projection.",
    "udl_layers.",
    "output_projection.",
)


def configure_stage(model: nn.Module, stage: str) -> list[str]:
    """Set ``requires_grad`` for one experiment stage and return trainable names."""
    stage = stage.upper()
    if stage not in {"A", "B", "C", "D"}:
        raise ValueError(f"unknown stage: {stage}")
    trainable: list[str] = []
    for name, parameter in model.named_parameters():
        enabled = (
            stage in {"A", "D"}
            or (stage == "B" and name.startswith(_RECONSTRUCTION_PREFIXES))
            or (stage == "C" and name.startswith("diagnosis_gate."))
        )
        parameter.requires_grad_(enabled)
        if enabled:
            trainable.append(name)
    if not trainable:
        raise ValueError(f"stage {stage} selected no parameters")
    return trainable


def optimizer_groups(model: nn.Module, stage: str, cfg: dict) -> list[dict]:
    """Return named optimizer groups; Stage D uses a smaller classifier LR."""
    stage = stage.upper()
    if stage != "D":
        params = [p for p in model.parameters() if p.requires_grad]
        return [{"name": f"stage_{stage}", "params": params, "lr": float(cfg["lr"])}]

    classifier = [
        p for name, p in model.named_parameters()
        if p.requires_grad and name.startswith("classifier.")
    ]
    other = [
        p for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("classifier.")
    ]
    return [
        {"name": "classifier", "params": classifier, "lr": float(cfg["classifier_lr"])},
        {"name": "ud_and_gate", "params": other, "lr": float(cfg["ud_lr"])},
    ]


def gate_statistics(values: np.ndarray | Iterable[float]) -> dict[str, float]:
    """Summarize gate values without NaNs for singleton batches."""
    array = np.asarray(list(values) if not isinstance(values, np.ndarray) else values,
                       dtype=np.float64).reshape(-1)
    if array.size == 0:
        return {key: 0.0 for key in (
            "gate_mean", "gate_std", "gate_p05", "gate_p50", "gate_p95"
        )}
    return {
        "gate_mean": float(array.mean()),
        "gate_std": float(array.std(ddof=0)),
        "gate_p05": float(np.quantile(array, 0.05)),
        "gate_p50": float(np.quantile(array, 0.50)),
        "gate_p95": float(np.quantile(array, 0.95)),
    }


def stage_loss(stage: str, outputs: dict, clean: torch.Tensor,
               labels: torch.Tensor, likelihood: str,
               joint_weights: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Route each stage to the objective it is intended to optimize."""
    stage = stage.upper()
    if stage == "C":
        loss = F.cross_entropy(outputs["logits"], labels)
        zero = loss.detach().new_zeros(())
        return loss, {
            "classification": loss.detach(), "reconstruction_nll": zero,
            "time": zero, "spectral": zero,
        }
    if stage == "B":
        weights = {"classification": 0.0, "nll": 1.0, "time": 0.4, "spectral": 0.2}
    elif stage == "D":
        weights = joint_weights
    else:
        raise ValueError(f"stage_loss only supports B/C/D, got {stage}")
    return udnet_caresnet_loss(
        outputs, clean, labels, likelihood=likelihood, weights=weights,
    )


def save_checkpoint_atomic(path: str | Path, model: nn.Module, model_name: str,
                           stage: str, cfg: dict, best_epoch: int,
                           best_val: float) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    base_cfg = cfg.get("base", cfg)
    model_cfg = base_cfg.get("model", {})
    data_cfg = base_cfg.get("data", {})
    payload = {
        "model_name": model_name,
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "stage": stage,
        "cfg": base_cfg,
        "experiment_cfg": cfg.get("experiment"),
        "best_epoch": int(best_epoch),
        "best_val": float(best_val),
    }
    if "in_channels" in model_cfg:
        payload["in_channels"] = int(model_cfg["in_channels"])
    if "num_classes" in model_cfg:
        payload["num_classes"] = int(model_cfg["num_classes"])
    if "class_names" in data_cfg:
        payload["class_names"] = list(data_cfg["class_names"])
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def parameter_snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()}


def parameter_delta_report(model: nn.Module,
                           before: dict[str, torch.Tensor]) -> dict[str, float]:
    return {
        name: float((parameter.detach().cpu() - before[name]).float().norm().item())
        for name, parameter in model.named_parameters()
    }


def write_history(history: list[dict], path: str | Path) -> None:
    if not history:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    keys = list(history[0].keys())
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def plot_live_history(history: list[dict], path: str | Path) -> None:
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = [row["global_epoch"] for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(x, [row["train_loss"] for row in history], label="train")
    axes[0, 0].plot(x, [row["val_loss"] for row in history], label="calib")
    axes[0, 0].set_title("Loss")
    axes[0, 0].legend()
    axes[0, 1].plot(x, [row["val_macro_f1"] for row in history], color="tab:green")
    axes[0, 1].set_title("Calibration macro-F1")
    axes[0, 1].set_ylim(0, 1)
    axes[1, 0].plot(x, [row["gate_mean"] for row in history], label="mean")
    axes[1, 0].fill_between(
        x,
        np.asarray([row["gate_mean"] for row in history]) - np.asarray([row["gate_std"] for row in history]),
        np.asarray([row["gate_mean"] for row in history]) + np.asarray([row["gate_std"] for row in history]),
        alpha=0.2,
    )
    axes[1, 0].set_title("Diagnosis raw-feature gate")
    axes[1, 0].set_ylim(0, 1)
    axes[1, 1].plot(x, [row.get("train_accuracy", 0.0) for row in history], label="train")
    axes[1, 1].plot(x, [row.get("val_accuracy", 0.0) for row in history], label="calib")
    axes[1, 1].set_title("Accuracy")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.grid(alpha=0.25)
        axis.set_xlabel("global epoch")
    for index in range(1, len(history)):
        if history[index]["stage"] != history[index - 1]["stage"]:
            for axis in axes.flat:
                axis.axvline(history[index]["global_epoch"] - 0.5, color="gray", linestyle="--", alpha=0.5)
    fig.tight_layout()
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    fig.savefig(temporary, dpi=140)
    plt.close(fig)
    temporary.replace(path)


def _set_stage_mode(model: nn.Module, stage: str) -> None:
    model.train()
    if stage == "B":
        model.classifier.eval()  # type: ignore[attr-defined]
        model.diagnosis_gate.eval()  # type: ignore[attr-defined]
    elif stage == "C":
        model.input_projection.eval()  # type: ignore[attr-defined]
        model.udl_layers.eval()  # type: ignore[attr-defined]
        model.output_projection.eval()  # type: ignore[attr-defined]
        model.classifier.eval()  # type: ignore[attr-defined]


@dataclass
class StageResult:
    stage: str
    checkpoint: Path
    best_epoch: int
    best_val: float
    epochs_run: int
    seconds: float


def run_stage(model: nn.Module, model_name: str, stage: str, train_loader,
              val_loader, device: torch.device, stage_cfg: dict,
              experiment_cfg: dict, out_dir: str | Path,
              history: list[dict], global_epoch: int,
              likelihood: str = "laplace",
              joint_weights: dict | None = None) -> tuple[StageResult, int]:
    """Train one stage, print live metrics and persist its best checkpoint."""
    stage = stage.upper()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_stage(model, stage)
    groups = optimizer_groups(model, stage, stage_cfg)
    optimizer = torch.optim.AdamW(
        groups, weight_decay=float(stage_cfg.get("weight_decay", 0.0))
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    before = parameter_snapshot(model)
    best_val = -float("inf")
    best_epoch = 0
    bad = 0
    start = time.time()
    checkpoint = out_dir / f"stage_{stage.lower()}_best.pt"
    epochs_run = 0

    for epoch in range(1, int(stage_cfg["epochs"]) + 1):
        epochs_run = epoch
        global_epoch += 1
        _set_stage_mode(model, stage)
        totals = {"loss": 0.0, "classification": 0.0, "reconstruction_nll": 0.0,
                  "time": 0.0, "spectral": 0.0}
        seen = correct = 0
        progress = tqdm(train_loader, desc=f"Stage {stage} epoch {epoch}/{stage_cfg['epochs']}",
                        unit="batch", dynamic_ncols=True)
        for batch in progress:
            if stage == "A":
                x, labels = batch
                clean = None
            else:
                x, clean, labels = batch
                clean = clean.to(device, non_blocking=True)
            x = x.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if stage == "A":
                    logits = model(x)
                    loss = F.cross_entropy(logits, labels)
                    zero = loss.detach().new_zeros(())
                    parts = {"classification": loss.detach(), "reconstruction_nll": zero,
                             "time": zero, "spectral": zero}
                else:
                    outputs = model.forward_with_details(x)  # type: ignore[attr-defined]
                    logits = outputs["logits"]
                    loss, parts = stage_loss(
                        stage, outputs, clean, labels, likelihood, joint_weights or {}
                    )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5.0
            )
            scaler.step(optimizer)
            scaler.update()
            batch_size = len(labels)
            seen += batch_size
            correct += int((logits.argmax(1) == labels).sum().item())
            totals["loss"] += float(loss.item()) * batch_size
            for key in ("classification", "reconstruction_nll", "time", "spectral"):
                totals[key] += float(parts[key].item()) * batch_size
            progress.set_postfix(
                loss=f"{totals['loss']/seen:.4f}",
                cls=f"{totals['classification']/seen:.4f}",
                nll=f"{totals['reconstruction_nll']/seen:.4f}",
                acc=f"{100*correct/seen:.2f}%",
            )

        model.eval()
        val_logits: list[torch.Tensor] = []
        val_labels: list[torch.Tensor] = []
        gates: list[np.ndarray] = []
        val_loss_total = 0.0
        with torch.no_grad():
            for x, labels in tqdm(val_loader, desc=f"Stage {stage} validation",
                                  unit="batch", dynamic_ncols=True, leave=False):
                x = x.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                if stage == "A":
                    logits = model(x)
                    batch_val_loss = F.cross_entropy(logits, labels)
                else:
                    outputs = model.forward_with_details(x)  # type: ignore[attr-defined]
                    logits = outputs["logits"]
                    gates.append(outputs["diagnosis_raw_weight"].flatten().float().cpu().numpy())
                    if stage == "B":
                        batch_val_loss, _ = stage_loss(
                            "B", outputs, x, labels, likelihood, joint_weights or {}
                        )
                    else:
                        batch_val_loss = F.cross_entropy(logits, labels)
                val_loss_total += float(batch_val_loss.item()) * len(labels)
                val_logits.append(logits.float().cpu())
                val_labels.append(labels.cpu())
        logits_np = torch.cat(val_logits).numpy()
        labels_np = torch.cat(val_labels).numpy()
        cls_metrics = classification_metrics(
            labels_np, logits_np.argmax(1), logits_np.shape[1]
        )
        val_loss = val_loss_total / max(len(labels_np), 1)
        gate_stats = gate_statistics(np.concatenate(gates) if gates else np.array([]))
        row = {
            "global_epoch": global_epoch, "stage": stage, "stage_epoch": epoch,
            "train_loss": totals["loss"] / max(seen, 1),
            "train_classification_loss": totals["classification"] / max(seen, 1),
            "train_reconstruction_nll": totals["reconstruction_nll"] / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "val_loss": val_loss,
            "val_accuracy": cls_metrics["accuracy"],
            "val_macro_f1": cls_metrics["macro_f1"],
            **gate_stats,
        }
        history.append(row)
        write_history(history, out_dir / "history.csv")
        plot_live_history(history, out_dir / "fig_training_live.png")
        score = -val_loss if stage == "B" else float(cls_metrics["macro_f1"])
        improved = score > best_val
        if improved:
            best_val, best_epoch, bad = score, epoch, 0
            save_checkpoint_atomic(
                checkpoint, model, model_name, stage, experiment_cfg, epoch, score
            )
        else:
            bad += 1
        print(
            f"Stage {stage} epoch {epoch:02d} | train_loss={row['train_loss']:.4f} "
            f"train_acc={row['train_accuracy']:.4f} | val_loss={val_loss:.4f} "
            f"val_acc={row['val_accuracy']:.4f} val_f1={row['val_macro_f1']:.4f} | "
            f"gate={row['gate_mean']:.4f}±{row['gate_std']:.4f}"
            + (" *" if improved else ""),
            flush=True,
        )
        if bad >= int(stage_cfg["patience"]):
            print(f"Stage {stage} early stop at epoch {epoch}, best={best_epoch}", flush=True)
            break

    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    deltas = parameter_delta_report(model, before)
    (out_dir / f"parameter_deltas_stage_{stage.lower()}.json").write_text(
        json.dumps(deltas, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    result = StageResult(stage, checkpoint, best_epoch, best_val, epochs_run,
                         time.time() - start)
    return result, global_epoch


__all__ = [
    "StageResult", "configure_stage", "optimizer_groups", "gate_statistics",
    "stage_loss", "save_checkpoint_atomic", "parameter_snapshot",
    "parameter_delta_report", "write_history", "plot_live_history", "run_stage",
]

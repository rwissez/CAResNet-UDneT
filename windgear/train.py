"""训练流程：早停、AMP、余弦学习率、最佳权重保存、训练日志。"""
from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from windgear.data.dataset import make_loader, make_paired_loader
from windgear.data.windowing import WindowedSet
from windgear.models import build_model, count_parameters
from windgear.models.caresnet_ud import CAResNetUD
from windgear.models.losses import caresnet_ud_loss
from windgear.models.udnet_caresnet import UDNetCAResNet
from windgear.models.udnet_losses import udnet_caresnet_loss
from windgear.plotting import plot_training_progress
from windgear.uncertainty.metrics import classification_metrics

logger = logging.getLogger(__name__)


def format_training_postfix(component_totals: Dict[str, float], n_seen: int,
                            correct: int, lr: float) -> Dict[str, str]:
    """Format running epoch metrics for a compact tqdm postfix."""
    denominator = max(int(n_seen), 1)
    return {
        "loss": f"{component_totals.get('loss', 0.0) / denominator:.4f}",
        "cls": f"{component_totals.get('classification', 0.0) / denominator:.4f}",
        "nll": f"{component_totals.get('reconstruction_nll', 0.0) / denominator:.4f}",
        "time": f"{component_totals.get('time', 0.0) / denominator:.4f}",
        "spec": f"{component_totals.get('spectral', 0.0) / denominator:.4f}",
        "acc": f"{100.0 * correct / denominator:.2f}%",
        "lr": f"{lr:.2e}",
    }


def _write_history(history: List[Dict[str, float]], path: Path) -> None:
    if not history:
        return
    temporary = path.with_name(f"{path.stem}.tmp{path.suffix}")
    with open(temporary, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


@dataclass
class TrainResult:
    checkpoint: Path
    best_epoch: int
    best_val: float
    history: List[Dict[str, float]] = field(default_factory=list)
    n_params: int = 0
    train_seconds: float = 0.0
    epochs_run: int = 0
    val_metric: str = "macro_f1"

    def to_dict(self) -> dict:
        return {
            "checkpoint": str(self.checkpoint),
            "best_epoch": self.best_epoch,
            "best_val": self.best_val,
            "n_params": self.n_params,
            "train_seconds": self.train_seconds,
            "epochs_run": self.epochs_run,
            "val_metric": self.val_metric,
        }


def split_train_val(train: WindowedSet, val_ratio: float = 0.15,
                    seed: int = 0) -> Tuple[WindowedSet, WindowedSet]:
    """按"文件组"划出验证集，避免同段信号的相邻窗口同时进入训练与验证。"""
    if "group" not in train.meta.columns or train.meta["group"].nunique() < 2:
        n = len(train)
        idx = np.random.default_rng(seed).permutation(n)
        cut = max(1, int(n * val_ratio))
        return train.subset(idx[cut:]), train.subset(idx[:cut])

    rng = np.random.default_rng(seed)
    val_groups = set()
    for cls, sub in train.meta.groupby("class"):
        groups = sorted(sub["group"].unique())
        if len(groups) <= 1:
            continue
        n_val = max(1, int(round(len(groups) * val_ratio)))
        val_groups.update(rng.choice(groups, size=n_val, replace=False).tolist())

    mask = train.meta["group"].isin(val_groups).to_numpy()
    if mask.sum() == 0 or (~mask).sum() == 0:
        n = len(train)
        idx = np.random.default_rng(seed).permutation(n)
        cut = max(1, int(n * val_ratio))
        return train.subset(idx[cut:]), train.subset(idx[:cut])
    return train.subset(np.where(~mask)[0]), train.subset(np.where(mask)[0])


def _build_optimizer(model: nn.Module, cfg: dict, lr: float) -> torch.optim.Optimizer:
    t = cfg["train"]
    name = str(t["optimizer"]).lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr,
                                 weight_decay=float(t["weight_decay"]))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr,
                                weight_decay=float(t["weight_decay"]))
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr,
                               momentum=0.9, weight_decay=float(t["weight_decay"]))
    raise ValueError(f"未知优化器: {name}")


def _build_scheduler(optimizer, cfg: dict, base_lr: float):
    t = cfg["train"]
    epochs = int(t["epochs"])
    warmup = int(t.get("warmup_epochs", 0))
    name = str(t.get("scheduler", "cosine")).lower()
    if name in ("none", "constant"):
        return None
    if name != "cosine":
        raise ValueError(f"未知调度器: {name}")
    warm = max(warmup, 0)

    def lr_lambda(epoch: int) -> float:
        if epoch < warm:
            return (epoch + 1) / max(warm, 1)
        progress = (epoch - warm) / max(epochs - warm, 1)
        return 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return sched


def train_model(model_name: str, train_ds: WindowedSet, calib_ds: WindowedSet,
                cfg: dict, device: torch.device, out_dir: str | Path,
                seed: int = 0, verbose: bool = True) -> TrainResult:
    """训练一个模型并保存最佳权重。calib 不参与训练/早停。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    mc = cfg["model"]
    model = build_model(
        model_name, in_channels=int(mc["in_channels"]),
        num_classes=int(mc["num_classes"]), dropout=float(mc["dropout"]),
        width_mult=float(mc["width_mult"]), head=str(mc["head"]),
        length=int(cfg["data"]["window_length"]),
        ud_config=mc.get("ud"),
    ).to(device)
    n_params = count_parameters(model)

    is_final_udnet = isinstance(model, UDNetCAResNet)
    # The real split has only two training recordings per class. Reserving one
    # internally discards half of the training sources, so the final model uses
    # all train recordings and the already independent calib split for early
    # stopping. Legacy experiments retain their original behavior.
    if is_final_udnet:
        tr, va = train_ds, calib_ds
    else:
        tr, va = split_train_val(train_ds, val_ratio=0.15, seed=seed)
    tcfg = cfg["train"]
    # 学习率可按模型覆盖：CAResNet 的跨通道归一化对学习率敏感，官方用 2e-4
    lr_overrides = tcfg.get("lr_overrides", {})
    lr_key = "caresnet" if model_name.startswith("caresnet_ud_") else model_name
    lr = float(lr_overrides.get(model_name, lr_overrides.get(lr_key, tcfg["lr"])))
    bs = int(tcfg["batch_size"])
    if is_final_udnet:
        train_loader = make_paired_loader(
            tr, bs, shuffle=True,
            corruption=mc.get("ud", {}).get("corruption"),
            num_workers=int(cfg["data"]["num_workers"]), seed=seed,
        )
    else:
        train_loader = make_loader(tr, bs, shuffle=True,
                                   num_workers=int(cfg["data"]["num_workers"]),
                                   augment=cfg["train"].get("augment", True),
                                   seed=seed)
    val_loader = make_loader(va, bs, shuffle=False,
                             num_workers=int(cfg["data"]["num_workers"]))

    # 类别权重（可选）
    weight = None
    if str(tcfg.get("class_weight", "none")) == "balanced":
        counts = np.bincount(tr.y, minlength=int(mc["num_classes"])).astype(float)
        w = counts.sum() / (len(counts) * np.maximum(counts, 1))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
        logger.info("使用平衡类别权重: %s", np.round(w, 3).tolist())

    opt = _build_optimizer(model, cfg, lr=lr)
    sched = _build_scheduler(opt, cfg, base_lr=lr)
    epochs = int(tcfg["epochs"])
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(weight=weight,
                                  label_smoothing=float(tcfg["label_smoothing"]))

    metric_name = str(tcfg["val_metric"])
    best_metric = -np.inf
    best_epoch = -1
    best_state: Optional[Dict[str, torch.Tensor]] = None
    patience = int(tcfg["early_stop_patience"])
    bad = 0
    history: List[Dict[str, float]] = []
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        running, n_seen, correct = 0.0, 0, 0
        component_totals = {
            "loss": 0.0, "classification": 0.0,
            "reconstruction_nll": 0.0, "time": 0.0, "spectral": 0.0,
        }
        train_progress = tqdm(
            train_loader,
            desc=f"{model_name} seed={seed} epoch {epoch + 1}/{epochs}",
            unit="batch", dynamic_ncols=True, leave=True, disable=not verbose,
        )
        for batch in train_progress:
            if is_final_udnet:
                x, clean, y = batch
                clean = clean.to(device, non_blocking=True)
            else:
                x, y = batch
                clean = None
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if isinstance(model, UDNetCAResNet):
                    ucfg = mc.get("ud", {})
                    outputs = model.forward_with_details(x)
                    logits = outputs["logits"]
                    loss, loss_parts = udnet_caresnet_loss(
                        outputs, clean, y,
                        likelihood=str(ucfg.get("likelihood", "gaussian")),
                        weights=ucfg.get("loss_weights"),
                        class_weight=weight,
                        label_smoothing=float(tcfg["label_smoothing"]),
                    )
                elif isinstance(model, CAResNetUD):
                    outputs = model.forward_with_uncertainty(x)
                    logits = outputs["logits_final"]
                    ucfg = mc.get("ud", {})
                    loss, legacy_parts = caresnet_ud_loss(
                        outputs, y,
                        use_aleatoric=model.uses_aleatoric,
                        use_fem=model.uses_fem,
                        lambda_aleatoric=float(ucfg.get("lambda_aleatoric", 0.25)),
                        lambda_feature=float(ucfg.get("lambda_feature", 0.0)),
                        label_smoothing=float(tcfg["label_smoothing"]),
                        class_weight=weight,
                    )
                    loss_parts = {
                        "loss": legacy_parts["loss"],
                        "classification": legacy_parts["ce"],
                        "reconstruction_nll": legacy_parts["aleatoric_nll"],
                        "time": legacy_parts["feature_reg"],
                        "spectral": legacy_parts["loss"].new_zeros(()),
                    }
                else:
                    logits = model(x)
                    loss = loss_fn(logits, y)
                    zero = loss.detach().new_zeros(())
                    loss_parts = {
                        "loss": loss.detach(), "classification": loss.detach(),
                        "reconstruction_nll": zero, "time": zero, "spectral": zero,
                    }
            scaler.scale(loss).backward()
            if float(tcfg["grad_clip"]) > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               float(tcfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            running += float(loss.item()) * len(y)
            n_seen += len(y)
            correct += int((logits.argmax(1) == y).sum().item())
            for name in component_totals:
                component_totals[name] += float(loss_parts[name].item()) * len(y)
            if verbose:
                train_progress.set_postfix(
                    format_training_postfix(
                        component_totals, n_seen, correct, opt.param_groups[0]["lr"]
                    ),
                    refresh=False,
                )

        model.eval()
        val_logits, val_y = [], []
        val_loss = 0.0
        with torch.no_grad():
            val_progress = tqdm(
                val_loader, desc=f"validation epoch {epoch + 1}/{epochs}",
                unit="batch", dynamic_ncols=True, leave=False, disable=not verbose,
            )
            for x, y in val_progress:
                x, y = x.to(device), y.to(device)
                if isinstance(model, UDNetCAResNet):
                    ucfg = mc.get("ud", {})
                    logits = model.forward_with_details(
                        x, mc_samples=int(ucfg.get("val_mc_samples", 4)),
                    )["logits"]
                elif isinstance(model, CAResNetUD):
                    ucfg = mc.get("ud", {})
                    logits = model.forward_with_uncertainty(
                        x,
                        mc_samples=int(ucfg.get("val_mc_samples", 4)),
                        aleatoric_samples=int(ucfg.get("val_aleatoric_samples", 4)),
                    )["logits_final"]
                else:
                    logits = model(x)
                val_loss += float(loss_fn(logits, y).item()) * len(y)
                val_logits.append(logits.float().cpu())
                val_y.append(y.cpu())
        vl = torch.cat(val_logits).numpy()
        vy = torch.cat(val_y).numpy()
        cm = classification_metrics(vy, vl.argmax(1), int(mc["num_classes"]))
        val_metrics = {"val_loss": val_loss / max(len(vy), 1),
                       "val_accuracy": cm["accuracy"],
                       "val_macro_f1": cm["macro_f1"]}
        metric = val_metrics["val_loss"] if metric_name == "loss" else val_metrics[f"val_{metric_name}"]

        row = {
            "epoch": epoch + 1,
            "train_loss": running / max(n_seen, 1),
            "train_classification_loss": component_totals["classification"] / max(n_seen, 1),
            "train_reconstruction_nll": component_totals["reconstruction_nll"] / max(n_seen, 1),
            "train_time_loss": component_totals["time"] / max(n_seen, 1),
            "train_spectral_loss": component_totals["spectral"] / max(n_seen, 1),
            "train_accuracy": correct / max(n_seen, 1),
            **val_metrics,
            "lr": opt.param_groups[0]["lr"],
        }
        history.append(row)
        _write_history(history, out_dir / "history.csv")
        if verbose and bool(tcfg.get("live_plot", True)):
            plot_training_progress(history, out_dir / "fig_training_live.png")

        improved = (metric < best_metric) if metric_name == "loss" else (metric > best_metric)
        if improved:
            best_metric = metric
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # Persist the best state immediately. A long GPU run must not lose
            # its usable checkpoint when the terminal or parent process exits
            # before the training loop reaches its normal epilogue.
            checkpoint_payload = {
                "model_name": model_name,
                "state_dict": best_state,
                "cfg": cfg,
                "seed": seed,
                "class_names": list(cfg["data"]["class_names"]),
                "in_channels": int(mc["in_channels"]),
                "num_classes": int(mc["num_classes"]),
                "best_epoch": best_epoch,
            }
            checkpoint_tmp = out_dir / "best.pt.tmp"
            torch.save(checkpoint_payload, checkpoint_tmp)
            checkpoint_tmp.replace(out_dir / "best.pt")
            bad = 0
        else:
            bad += 1

        if verbose:
            logger.info(
                "epoch %02d | total %.4f cls %.4f nll %.4f time %.4f spec %.4f | "
                "acc %.4f | val_loss %.4f val_acc %.4f f1 %.4f | lr %.2e%s",
                epoch + 1, row["train_loss"], row["train_classification_loss"],
                row["train_reconstruction_nll"], row["train_time_loss"],
                row["train_spectral_loss"], row["train_accuracy"],
                val_metrics["val_loss"], val_metrics["val_accuracy"],
                val_metrics["val_macro_f1"], row["lr"],
                " *" if improved else "",
            )
        if sched is not None:
            sched.step()
        if bad >= patience:
            logger.info("早停于 epoch %d（最佳 %d）", epoch + 1, best_epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt = out_dir / "best.pt"
    torch.save({
        "model_name": model_name,
        "state_dict": best_state if best_state is not None else model.state_dict(),
        "cfg": cfg,
        "seed": seed,
        "class_names": list(cfg["data"]["class_names"]),
        "in_channels": int(mc["in_channels"]),
        "num_classes": int(mc["num_classes"]),
        "best_epoch": best_epoch,
    }, ckpt)

    _write_history(history, out_dir / "history.csv")

    result = TrainResult(
        checkpoint=ckpt, best_epoch=best_epoch,
        best_val=float(best_metric), history=history, n_params=n_params,
        train_seconds=time.time() - t0, epochs_run=len(history),
        val_metric=metric_name,
    )
    # Persist a compact training summary so an interrupted evaluation can be
    # resumed without retraining or losing the recorded runtime.
    (out_dir / "train_info.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("训练完成: %s | 参数量 %.1fK | %.1fs | best %s=%.4f",
                model_name, n_params / 1e3, result.train_seconds,
                metric_name, result.best_val)
    return result


def load_model_from_checkpoint(path: str | Path, device: torch.device) -> Tuple[nn.Module, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    model = build_model(
        ckpt["model_name"], in_channels=ckpt["in_channels"],
        num_classes=ckpt["num_classes"], dropout=float(cfg["model"]["dropout"]),
        width_mult=float(cfg["model"]["width_mult"]), head=str(cfg["model"]["head"]),
        length=int(cfg["data"]["window_length"]),
        ud_config=cfg["model"].get("ud"),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt

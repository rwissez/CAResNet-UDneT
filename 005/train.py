"""Train 005 with classwise feature alignment between training speeds."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from model import AlignedFeatureCAResNet
from losses import classwise_coral_loss
from windgear.config import load_config, resolve_device, set_seed
from windgear.data.dataset import build_datasets, make_loader
from windgear.experiment import _plots, _save_predictions
from windgear.uncertainty.evaluator import evaluate_split, fit_calibration
from sklearn.metrics import accuracy_score, f1_score


def load_setup(path: Path) -> tuple[dict, dict, Path]:
    exp = json.loads(path.read_text(encoding="utf-8"))
    cfg = load_config((path.parent / exp["base_config"]).resolve())
    out = (path.parent / exp["output_dir"]).resolve()
    return exp, cfg, out


def load_backbone(model: AlignedFeatureCAResNet, path: Path) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    model.classifier.load_state_dict(state, strict=True)


def write_history(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_history(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for key in ("train_loss", "classification", "consistency", "alignment"):
        axes[0].plot(epochs, [row[key] for row in rows], label=key)
    axes[0].set(xlabel="Epoch", ylabel="Loss")
    axes[0].legend(fontsize=8)
    for key in ("val_accuracy", "val_macro_f1"):
        axes[1].plot(epochs, [row[key] for row in rows], label=key)
    axes[1].set(xlabel="Epoch", ylabel="Validation score", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    logits, labels, gates, disagreement = [], [], [], []
    for x, y in loader:
        out = model.forward_with_details(x.to(device))
        logits.append(out["logits"].float().cpu().numpy())
        labels.append(y.numpy())
        gates.append(out["feature_gate"].mean((1, 2)).float().cpu().numpy())
        disagreement.append(out["feature_disagreement"].mean((1, 2)).float().cpu().numpy())
    return (np.concatenate(logits), np.concatenate(labels),
            np.concatenate(gates), np.concatenate(disagreement))


def run(config_path: Path, device_name: str, smoke: bool = False) -> Path:
    exp, cfg, out_dir = load_setup(config_path)
    if smoke:
        out_dir = out_dir.parent / "smoke"
        cfg["data"]["max_windows_per_file"] = 2
        exp.update(epochs=1, patience=1, batch_size=2, mc_samples=2)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.json").write_text(
        json.dumps({"experiment": exp, "base": cfg}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    set_seed(int(exp["seed"]))
    device = resolve_device(device_name)
    data = build_datasets(cfg, run_quality=False)
    workers = int(cfg["data"]["num_workers"])
    train = make_loader(data["train"], int(exp["batch_size"]), True, workers, seed=int(exp["seed"]))
    calib = make_loader(data["calib"], int(cfg["eval"]["batch_size"]), False, workers)
    model = AlignedFeatureCAResNet(
        length=int(cfg["data"]["window_length"]),
        num_classes=int(cfg["model"]["num_classes"]),
        dropout=float(exp["dropout"]), mc_samples=int(exp["mc_samples"]),
    )
    init_path = (config_path.parent / exp["init_checkpoint"]).resolve()
    if not init_path.is_file():
        raise FileNotFoundError(f"Fair Stage A checkpoint required: {init_path}")
    load_backbone(model, init_path)
    model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.classifier.parameters(), "lr": float(exp["backbone_lr"])},
        {"params": list(model.correction.parameters()) + list(model.gate.parameters()),
         "lr": float(exp["adapter_lr"])},
    ], weight_decay=float(exp["weight_decay"]))
    # Fixed class/speed pools use training files only. Calib is never optimized on.
    train_meta = data["train"].meta.reset_index(drop=True)
    speeds = sorted(train_meta["speed"].unique().tolist())
    if len(speeds) != 2:
        raise ValueError(f"005 expects two training speeds, got {speeds}")
    pools = {}
    for speed in speeds:
        for cls in range(int(cfg["model"]["num_classes"])):
            idx = np.flatnonzero((train_meta["speed"].to_numpy() == speed) &
                                 (data["train"].y == cls))
            if len(idx) < 2:
                raise ValueError(f"insufficient train windows: speed={speed}, class={cls}")
            pools[(speed, cls)] = torch.from_numpy(data["train"].x[idx])
    rows = []
    best, stale = -1.0, 0
    started = time.monotonic()
    for epoch in range(1, int(exp["epochs"]) + 1):
        model.train()
        total_loss = total_cls = total_cons = total_align = seen = 0.0
        progress = tqdm(train, desc=f"005 epoch {epoch}/{exp['epochs']}", leave=False)
        for x, y in progress:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model.forward_with_details(x)
            logits = output["logits"]
            cls = F.cross_entropy(logits, y)
            if float(exp["consistency_weight"]) > 0:
                perturbed = x + torch.randn_like(x) * float(exp["consistency_noise_std"])
                other = model(perturbed)
                cons = F.mse_loss(F.softmax(other, dim=1), F.softmax(logits.detach(), dim=1))
            else:
                cons = cls.new_zeros(())
            if float(exp["alignment_weight"]) > 0:
                xa, xb, domain_labels = [], [], []
                for category in y.unique().tolist():
                    category = int(category)
                    for speed, side in ((speeds[0], xa), (speeds[1], xb)):
                        pool = pools[(speed, category)]
                        selected = torch.randint(len(pool), (2,))
                        side.append(pool[selected])
                    domain_labels.extend((category, category))
                source = torch.cat(xa).to(device)
                target = torch.cat(xb).to(device)
                label_pair = torch.tensor(domain_labels, device=device)
                feat_a = model.forward_with_details(source)["corrected_feature"]
                feat_b = model.forward_with_details(target)["corrected_feature"]
                align = classwise_coral_loss(feat_a, feat_b, label_pair)
            else:
                align = cls.new_zeros(())
            loss = cls + float(exp["consistency_weight"]) * cons + float(exp["alignment_weight"]) * align
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            n = len(y)
            seen += n
            total_loss += loss.item() * n
            total_cls += cls.item() * n
            total_cons += cons.item() * n
            total_align += align.item() * n
            progress.set_postfix(loss=f"{total_loss/seen:.4f}", cls=f"{total_cls/seen:.4f}",
                                 consistency=f"{total_cons/seen:.4f}", alignment=f"{total_align/seen:.4f}")
        cal_logits, cal_y, cal_gate, cal_disagreement = collect(model, calib, device)
        pred = cal_logits.argmax(1)
        val_f1 = float(f1_score(cal_y, pred, average="macro"))
        row = {"epoch": epoch, "train_loss": total_loss / seen,
               "classification": total_cls / seen, "consistency": total_cons / seen,
               "alignment": total_align / seen,
               "val_accuracy": float(accuracy_score(cal_y, pred)), "val_macro_f1": val_f1,
               "gate_mean": float(cal_gate.mean()), "gate_std": float(cal_gate.std()),
               "feature_disagreement": float(cal_disagreement.mean())}
        rows.append(row)
        write_history(rows, out_dir / "history.csv")
        plot_history(rows, out_dir / "fig_training_live.png")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if val_f1 > best:
            best, stale = val_f1, 0
            torch.save({"model_name": "aligned_feature_caresnet", "state_dict": model.state_dict(),
                        "experiment": exp, "best_epoch": epoch, "best_val_macro_f1": best},
                       out_dir / "best.pt")
        else:
            stale += 1
            if stale >= int(exp["patience"]):
                break
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device,
                                     weights_only=False)["state_dict"])
    cal_logits, cal_y, _, _ = collect(model, calib, device)
    context = fit_calibration(cal_logits, cal_y, cfg)
    result = {"model": "aligned_feature_caresnet", "seed": exp["seed"],
              "best_val_macro_f1": best, "epochs_run": len(rows),
              "train_seconds": time.monotonic() - started,
              "temperature": context["temperature"]}
    for split, label in (("test", "test"), ("test_ood", "ood")):
        loader = make_loader(data[split], int(cfg["eval"]["batch_size"]), False, workers)
        logits, y, gate, disagreement = collect(model, loader, device)
        evaluation = evaluate_split(logits, y, cfg, context)
        result[label] = {key: evaluation[key] for key in ("V0", "V2", "selective", "per_class")}
        result[label]["feature_gate"] = {"mean": float(gate.mean()), "std": float(gate.std())}
        result[label]["feature_disagreement"] = {"mean": float(disagreement.mean())}
        suffix = "" if label == "test" else "_ood"
        _save_predictions(evaluation, data[split].meta.reset_index(drop=True),
                          cfg["data"]["class_names"], out_dir / f"predictions{suffix}.csv")
        _plots(evaluation, logits, y, cfg, out_dir, suffix=suffix, title_suffix=" (005)")
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(run(args.config.resolve(), args.device, args.smoke))

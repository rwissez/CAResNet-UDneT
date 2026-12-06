"""One invocation: frozen original -> residual correction -> learned risk gate."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "003"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score
from tqdm import tqdm

from staged_training import run_stage
from windgear.config import load_config, resolve_device, set_seed
from windgear.data.dataset import build_datasets, make_loader
from windgear.models import build_model
from windgear.uncertainty.evaluator import fit_calibration, evaluate_split
from pipeline_model import CorrectionBranch, ReliabilityHead, LocalGate, decision_features, error_targets
from pipeline_data import encode, audit_splits, speed_folds, checkpoint_hash
from pipeline_eval import predict, export_stream, metrics, paired_transitions, write_json


def freeze(module):
    module.eval()
    module.requires_grad_(False)
    return module


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def log_history(path, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(path / "history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(frame.epoch, frame.loss, label="train loss")
    axes[0].set_ylabel("Loss")
    axes[1].plot(frame.epoch, frame.val_f1, label="calib macro-F1")
    axes[1].set_ylabel("Macro-F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path / "training.png", dpi=140)
    plt.close(fig)


def baseline(datasets, cfg, exp, device, path, epochs):
    model = build_model("caresnet", in_channels=1, num_classes=5, dropout=0., width_mult=1.,
                        head="flatten", length=exp["length"]).to(device)
    stage_cfg = dict(exp["baseline_train"], epochs=epochs)
    result, _ = run_stage(model, "caresnet", "A",
                          make_loader(datasets["train"], stage_cfg["batch_size"], True, 0, seed=exp["seed"]),
                          make_loader(datasets["calib"], stage_cfg["batch_size"], False, 0),
                          device, stage_cfg, {"base": cfg, "experiment": exp}, path, [], 0)
    return freeze(model)


def correction(train, val, head, exp, device, path, epochs):
    path.mkdir(parents=True, exist_ok=True)
    branch = CorrectionBranch(train["features"].shape[1]).to(device)
    branch.fit_normalization(train["descriptors"].to(device))
    optimizer = torch.optim.AdamW(branch.parameters(), lr=exp["correction_lr"], weight_decay=1e-4)
    def score():
        pred = predict(val, head, branch, None, None, device, "B")
        return f1_score(val["labels"], pred["logits"].argmax(1), labels=range(5), average="macro", zero_division=0)
    best, bad, rows, best_epoch = float(score()), 0, [], 0
    save(path / "best.pt", {"state_dict": branch.state_dict(), "epoch": 0, "val_f1": best})
    for epoch in range(1, epochs+1):
        branch.train()
        values = []
        indices = torch.randperm(len(train["labels"]))
        for ids in tqdm(indices.split(exp["batch_size"]), desc=f"{path.name} B {epoch}/{epochs}", leave=False):
            raw, d, y = [train[k][ids].to(device) for k in ("features", "descriptors", "labels")]
            delta = branch(raw, d)
            base_logits = head(raw.flatten(1)).detach()
            logits = head((raw+delta).flatten(1))
            ce = F.cross_entropy(logits, y, reduction="none")
            base_ce = F.cross_entropy(base_logits, y, reduction="none")
            harm = (F.relu(ce-base_ce) * base_logits.argmax(1).eq(y)).mean()
            relative = (delta.square().mean((1, 2)) / raw.square().mean((1, 2)).clamp_min(1e-6)).mean()
            loss = ce.mean() + exp["preserve_weight"]*harm + exp["residual_weight"]*relative
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(branch.parameters(), 5.)
            optimizer.step()
            values.append(float(loss.detach()))
        val_f1 = float(score())
        row = {"epoch": epoch, "loss": float(np.mean(values)), "val_f1": val_f1}
        rows.append(row)
        print(json.dumps({"stage": str(path), **row}), flush=True)
        log_history(path, rows)
        if val_f1 > best + 1e-8:
            best, bad, best_epoch = val_f1, 0, epoch
            save(path / "best.pt", {"state_dict": branch.state_dict(), "epoch": epoch, "val_f1": best})
        else:
            bad += 1
        if bad >= exp["patience"]:
            break
    branch.load_state_dict(torch.load(path / "best.pt", weights_only=False, map_location=device)["state_dict"])
    write_json(path / "selection.json", {"best_epoch": best_epoch, "calib_macro_f1": best, "epochs_run": len(rows)})
    return freeze(branch)


@torch.no_grad()
def make_oof(cache, branch, head, device, batch_size):
    chunks = {k: [] for k in ("features", "delta", "risk_inputs", "base_logits", "corrected_logits")}
    for ids in torch.arange(len(cache["labels"])).split(batch_size):
        raw, d = cache["features"][ids].to(device), cache["descriptors"][ids].to(device)
        delta = branch(raw, d)
        a, b = head(raw.flatten(1)), head((raw+delta).flatten(1))
        for key, val in zip(chunks, [raw, delta, decision_features(a, b, raw, delta), a, b]):
            chunks[key].append(val.cpu())
    return {**{key: torch.cat(v) for key, v in chunks.items()}, "labels": cache["labels"], "meta": cache["meta"]}


def gated_training(folds, val, head, branch, exp, device, path):
    path.mkdir(parents=True, exist_ok=True)
    risk = ReliabilityHead().to(device)
    inputs = torch.cat([f["risk_inputs"] for f, _ in folds]).to(device)
    targets = torch.cat([error_targets(f["base_logits"], f["labels"]) for f, _ in folds]).to(device)
    write_json(path / "risk_targets.json", {"windows": len(targets), "errors": int(targets.sum()),
               "source": "file-held-out training predictions; actual base error, no artificial confidence"})
    optimizer = torch.optim.AdamW(risk.parameters(), lr=exp["risk_lr"])
    risk_rows = []
    for epoch in range(1, exp["risk_epochs"]+1):
        losses = []
        for ids in torch.randperm(len(targets), device=device).split(exp["batch_size"]):
            loss = F.binary_cross_entropy_with_logits(risk(inputs[ids]), targets[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        row = {"epoch": epoch, "bce": float(np.mean(losses))}
        risk_rows.append(row)
        print(json.dumps({"stage": "C-risk", **row}), flush=True)
    pd.DataFrame(risk_rows).to_csv(path / "risk_history.csv", index=False)
    freeze(risk)
    gate = LocalGate(val["features"].shape[1]).to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=exp["gate_lr"], weight_decay=1e-4)
    def score():
        out = predict(val, head, branch, risk, gate, device, "C")
        return float(f1_score(val["labels"], out["logits"].argmax(1), labels=range(5), average="macro", zero_division=0))
    best, bad, rows, best_epoch = score(), 0, [], 0
    save(path / "best.pt", {"gate": gate.state_dict(), "risk": risk.state_dict(), "epoch": 0, "val_f1": best})
    for epoch in range(1, exp["gate_epochs"]+1):
        gate.train()
        losses, means = [], []
        for fold, fold_head in folds:
            for ids in torch.randperm(len(fold["labels"])).split(exp["batch_size"]):
                raw, delta, ri, y, a, b = [fold[k][ids].to(device) for k in
                        ("features", "delta", "risk_inputs", "labels", "base_logits", "corrected_logits")]
                with torch.no_grad():
                    u = risk(ri).sigmoid()
                    cea, ceb = F.cross_entropy(a, y, reduction="none"), F.cross_entropy(b, y, reduction="none")
                    advantage = (cea-ceb).sigmoid()
                g = gate(raw, delta, u)
                logits = fold_head((raw+g*delta).flatten(1))
                ce = F.cross_entropy(logits, y, reduction="none")
                harm = (F.relu(ce-cea) * a.argmax(1).eq(y)).mean()
                loss = ce.mean() + exp["preserve_weight"]*harm + exp["gate_advantage_weight"]*F.binary_cross_entropy(g.mean((1, 2)), advantage)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gate.parameters(), 5.)
                optimizer.step()
                losses.append(float(loss.detach()))
                means.append(float(g.detach().mean()))
        val_f1 = score()
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "val_f1": val_f1, "gate_mean": float(np.mean(means))}
        rows.append(row)
        print(json.dumps({"stage": "C-gate", **row}), flush=True)
        log_history(path, rows)
        if val_f1 > best + 1e-8:
            best, bad, best_epoch = val_f1, 0, epoch
            save(path / "best.pt", {"gate": gate.state_dict(), "risk": risk.state_dict(), "epoch": epoch, "val_f1": best})
        else:
            bad += 1
        if bad >= exp["patience"]:
            break
    saved = torch.load(path / "best.pt", map_location=device, weights_only=False)
    gate.load_state_dict(saved["gate"])
    write_json(path / "selection.json", {"best_epoch": best_epoch, "calib_macro_f1": best, "epochs_run": len(rows)})
    return freeze(risk), freeze(gate)


def run(args):
    os.chdir(ROOT)
    # Small convolutions and calibration are slower with oversized CPU pools.
    torch.set_num_threads(2)
    config_path = Path(args.config).resolve()
    exp = json.loads(config_path.read_text(encoding="utf-8"))
    output = Path(args.output).resolve() if args.output else (config_path.parent / exp["output_dir"]).resolve()
    if args.smoke and not args.output:
        output = output.parent / "smoke_007"
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output is not empty: {output}; use --output with a new directory")
    output.mkdir(parents=True, exist_ok=True)
    cfg = load_config((config_path.parent / exp["base_config"]).resolve())
    cfg["data"].update(window_length=exp["length"], window_stride=exp["length"]//2)
    cfg["model"]["name"] = "caresnet"
    cfg["calibration"]["method"] = "temperature"
    if args.smoke:
        cfg["data"]["max_windows_per_file"] = 2
        for key in ("fold_baseline_epochs", "correction_epochs", "fold_correction_epochs", "risk_epochs", "gate_epochs"):
            exp[key] = 1
    device = resolve_device(args.device)
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA requested but unavailable")
    set_seed(exp["seed"])
    write_json(output / "resolved_config.json", {"base": cfg, "experiment": exp, "smoke": args.smoke})
    started = time.time()
    datasets = build_datasets(cfg, run_quality=False)
    audit_splits(datasets)
    model = build_model("caresnet", in_channels=1, num_classes=5, dropout=0., width_mult=1., head="flatten", length=exp["length"]).to(device)
    source = (config_path.parent / exp["baseline"]).resolve()
    if args.fresh_baseline:
        model = baseline(datasets, cfg, exp, device, output / "baseline", 1 if args.smoke else exp["baseline_train"]["epochs"])
        source = output / "baseline" / "stage_a_best.pt"
    checkpoint = torch.load(source, map_location=device, weights_only=False)
    source_data = checkpoint["cfg"]["data"]
    for key in ("window_length", "window_stride", "channels", "normalize", "class_names"):
        if source_data[key] != cfg["data"][key]:
            raise ValueError(f"Baseline/data mismatch: {key}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    freeze(model)
    save(output / "stage_a.pt", {"state_dict": model.state_dict(), "source": str(source), "source_sha256": checkpoint_hash(source), "cfg": cfg})
    print(f"Stage A: {'freshly trained' if args.fresh_baseline else 'reused'} frozen baseline {source}", flush=True)
    caches = {name: encode(model, datasets[name], device) for name in ("train", "calib")}
    names = cfg["data"]["class_names"]
    for name, cache in caches.items():
        export_stream(output / "A" / f"{name}.csv", cache, predict(cache, model.fc, None, None, None, device, "A"), names)
    branch = correction(caches["train"], caches["calib"], model.fc, exp, device, output / "B", exp["correction_epochs"])
    for name, cache in caches.items():
        export_stream(output / "B" / f"{name}.csv", cache, predict(cache, model.fc, branch, None, None, device, "B"), names)
    folds = []
    for i, (train_ids, held_ids) in enumerate(speed_folds(datasets["train"].meta)):
        fold_dir = output / "oof" / f"fold_{i}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_ds = {"train": datasets["train"].subset(train_ids), "calib": datasets["calib"]}
        held_ds = datasets["train"].subset(held_ids)
        write_json(fold_dir / "manifest.json", {"train_files": sorted(set(fold_ds["train"].meta.file)),
                   "held_files": sorted(set(held_ds.meta.file)), "initialization": "random; no main baseline warm-start"})
        set_seed(exp["seed"] + i + 100)
        fold_model = baseline(fold_ds, cfg, exp, device, fold_dir, exp["fold_baseline_epochs"])
        tr, va, held = [encode(fold_model, ds, device) for ds in (fold_ds["train"], fold_ds["calib"], held_ds)]
        fold_branch = correction(tr, va, fold_model.fc, exp, device, fold_dir / "B", exp["fold_correction_epochs"])
        fold = make_oof(held, fold_branch, fold_model.fc, device, exp["batch_size"])
        save(fold_dir / "held_stream.pt", fold)
        folds.append((fold, freeze(copy.deepcopy(fold_model.fc))))
        del fold_model, fold_branch, tr, va, held
    risk, gate = gated_training(folds, caches["calib"], model.fc, branch, exp, device, output / "C")
    save(output / "final_model.pt", {"backbone": model.state_dict(), "correction": branch.state_dict(),
         "risk": risk.state_dict(), "gate": gate.state_dict(), "cfg": cfg, "experiment": exp,
         "baseline_sha256": checkpoint_hash(source)})
    from pipeline_evaluate import evaluate_saved
    evaluate_saved(output, device)
    write_json(output / "completed.json", {"seconds": time.time()-started, "smoke": args.smoke,
               "status": "complete", "test_used_for_gradient_or_selection": False})
    print(f"COMPLETE: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "config.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fresh-baseline", action="store_true", help="Train A from random initialization instead of reusing 006")
    run(parser.parse_args())

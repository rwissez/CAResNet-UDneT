"""027-B/C fold-safe raw-waveform fine-tuning and inference."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train027", Path(__file__).with_name("train_waveform.py"))
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
heads = train.heads


def initialize(checkpoint: Path, head_name: str, strategy: str, head_checkpoint: Path | None = None):
    from windgear.models import build_model
    backbone = build_model("caresnet", in_channels=1, num_classes=5, length=4096)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    backbone.load_state_dict(saved["state_dict"], strict=True)
    model = heads.MultiTaskCAResNet(backbone, head_name)
    if head_checkpoint is not None:
        model.head2.load_state_dict(torch.load(head_checkpoint, map_location="cpu", weights_only=False)["head"])
    heads.configure_trainable(model, strategy)
    return model


def fit(model, signal, labels, strategy, epochs, device, seed, mtl_weight=1.0, max_steps=None):
    torch.manual_seed(seed)
    if strategy != "C":
        keep = np.isin(labels.numpy(), [0, 3])
        signal, labels = signal[keep], labels[keep]
    loader = DataLoader(TensorDataset(signal, labels), batch_size=4, shuffle=True)
    base = [p for p in model.backbone.stage3.parameters() if p.requires_grad]
    head = list(model.head2.parameters())
    if strategy == "C":
        head += list(model.backbone.fc.parameters())
    groups = [{"params": head, "lr": 1e-4}]
    if base:
        groups.append({"params": base, "lr": 1e-5})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    model.to(device).train()
    for epoch in range(epochs):
        losses = []
        for step, (x, y) in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            opt.zero_grad(set_to_none=True)
            z5, z2 = model(x.to(device))
            loss = heads.multitask_loss(z5, z2, y.to(device), mtl_weight) if strategy == "C" else heads.group2_loss(z2, y.to(device))
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        print(json.dumps({"strategy": strategy, "epoch": epoch + 1, "loss": float(np.mean(losses))}), flush=True)
    return model.eval()


@torch.no_grad()
def predict(model, signal, device):
    model.to(device).eval()
    return np.concatenate([model(batch.to(device))[1].softmax(1).cpu().numpy() for batch in signal.split(32)])


def run(strategy: str, output: Path, epochs: int, device: str, head_name: str, mtl_weight: float, mode: str = "both", a_dir: Path | None = None, max_steps=None):
    cfg = json.loads((ROOT / "015/b/outputs_40/pipeline/resolved_config.json").read_text(encoding="utf-8"))["base"]
    datasets = train.build_datasets(cfg, use_cache=True, run_quality=False)
    src = datasets["train"]
    meta = train.identify_windows(src)
    speeds = sorted(meta.speed.unique())
    if len(speeds) != 4 or meta.file.nunique() != 20:
        raise ValueError("noncanonical source split")
    output.mkdir(parents=True, exist_ok=True)
    a_dir = a_dir or ROOT / "027/outputs/run_300win/A"
    oof = np.full((len(meta), 2), np.nan)
    for k, speed in enumerate(speeds) if mode != "full" else []:
        held = meta.speed.to_numpy() == speed
        ckpt = ROOT / f"015/b/outputs_40/pipeline/oof/fold_{k}/stage_a_best.pt"
        manifest = json.loads((ckpt.parent / "manifest.json").read_text(encoding="utf-8"))
        if set(meta.loc[held, "file"]) != set(manifest["held_files"]) or set(meta.loc[~held, "file"]) != set(manifest["train_files"]):
            raise ValueError("LOSO checkpoint source mismatch")
        head_ckpt = a_dir / f"{head_name}_fold{k}.pt"
        model = initialize(ckpt, head_name, strategy, head_ckpt)
        model = fit(model, torch.from_numpy(src.x[~held]).float(), torch.from_numpy(src.y[~held]).long(), strategy, epochs, device, k, mtl_weight, max_steps)
        oof[held] = predict(model, torch.from_numpy(src.x[held]).float(), device)
        torch.save({"model": model.cpu().state_dict(), "strategy": strategy, "held_speed": float(speed), "train_files": manifest["train_files"], "held_files": manifest["held_files"]}, output / f"fold{k}.pt")
    if mode != "full":
        pd.DataFrame({"sample_id": meta.sample_id, "file": meta.file, "speed": meta.speed, "y_true": src.y, "p_healthy": oof[:, 0], "p_root_crack": oof[:, 1]}).to_csv(output / "source_oof.csv", index=False)
    if mode == "oof":
        return
    full_ckpt = ROOT / "015/b/outputs_40/pipeline/stage_a.pt"
    head_ckpt = a_dir / "head2_full.pt"
    model = initialize(full_ckpt, head_name, strategy, head_ckpt)
    model = fit(model, torch.from_numpy(src.x).float(), torch.from_numpy(src.y).long(), strategy, epochs, device, 0, mtl_weight, max_steps)
    torch.save({"model": model.cpu().state_dict(), "strategy": strategy, "train_files": sorted(meta.file.unique())}, output / "full.pt")
    for split in ("calib", "test", "test_ood"):
        ds = datasets[split]
        prob = predict(model, torch.from_numpy(ds.x).float(), device)
        target_meta = train.identify_windows(ds)
        pd.DataFrame({"sample_id": target_meta.sample_id, "file": target_meta.file, "speed": target_meta.speed, "y_true": ds.y, "p_healthy": prob[:, 0], "p_root_crack": prob[:, 1]}).to_csv(output / f"{split}.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["B_last", "B_full", "C"], required=True)
    p.add_argument("--head", required=True, choices=list(heads.HEADS))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mtl-weight", type=float, default=1.0)
    p.add_argument("--mode", choices=["oof", "full", "both"], default="both")
    p.add_argument("--a-dir", type=Path)
    p.add_argument("--max-steps", type=int, help="smoke only; cap batches per epoch")
    a = p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    run(a.strategy, a.output, a.epochs, a.device, a.head, a.mtl_weight, a.mode, a.a_dir, a.max_steps)


if __name__ == "__main__":
    main()

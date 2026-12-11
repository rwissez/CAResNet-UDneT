"""027-A: source-speed OOF training of frozen-backbone Group-2 heads."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "007"))
from windgear.data.dataset import build_datasets
from windgear.models import build_model
from pipeline_data import identify_windows

spec = importlib.util.spec_from_file_location("heads027", Path(__file__).with_name("waveform_heads.py"))
heads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(heads)


def load_cache(path: Path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    features, labels, meta = obj["features"].float(), obj["labels"].long(), obj["meta"].copy().reset_index(drop=True)
    if features.shape[1:] != (192, 64) or len(features) != len(labels) or len(meta) != len(labels):
        raise ValueError("feature cache shape or row mismatch")
    if "speed" not in meta or "file" not in meta:
        raise ValueError("feature cache requires file and speed")
    return features, labels, meta


def fit_head(features, labels, head_name, epochs, device, seed=0, max_steps=None):
    torch.manual_seed(seed)
    mask = (labels == 0) | (labels == 3)
    if not mask.any() or len(torch.unique(labels[mask])) != 2:
        raise ValueError("training requires both Group-2 labels")
    model = heads.HEADS[head_name]().to(device)
    loader = DataLoader(TensorDataset(features[mask], (labels[mask] == 3).long()), batch_size=64, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    model.train()
    for _ in range(epochs):
        for step, (x, y) in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def score(model, features, device):
    return np.concatenate([model(x.to(device)).softmax(1).cpu().numpy()
                           for x in features.split(256)], axis=0)


@torch.no_grad()
def encode_backbone(backbone, signal: torch.Tensor, device: str):
    backbone.eval()
    return torch.cat([backbone.forward_feature_map(batch.to(device)).cpu()
                      for batch in signal.split(32)])


def fold_feature_cache(dataset, checkpoint: Path, held_speed: float, out: Path, device: str):
    """Re-encode every source window with the checkpoint specific to this fold."""
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    manifest = json.loads((checkpoint.parent / "manifest.json").read_text(encoding="utf-8"))
    meta = identify_windows(dataset)
    train_files = set(manifest["train_files"])
    held_files = set(manifest["held_files"])
    source_files = set(meta.file.astype(str))
    if train_files & held_files or train_files | held_files != source_files:
        raise ValueError("fold checkpoint file manifest mismatch")
    if set(meta.loc[meta.speed == held_speed, "file"]) != held_files:
        raise ValueError("checkpoint held speed does not match fold")
    backbone = build_model("caresnet", in_channels=1, num_classes=5, length=4096)
    backbone.load_state_dict(checkpoint_data["state_dict"], strict=True)
    backbone.to(device)
    feature = encode_backbone(backbone, torch.from_numpy(dataset.x).float(), device)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": feature, "labels": torch.from_numpy(dataset.y).long(),
                "meta": meta, "held_speed": held_speed,
                "backbone_checkpoint": str(checkpoint), "train_files": sorted(train_files),
                "held_files": sorted(held_files)}, out)
    return feature


def run(cache: Path, output: Path, epochs: int, device: str, max_steps=None):
    cfg = json.loads((ROOT / "015/b/outputs_40/pipeline/resolved_config.json").read_text(encoding="utf-8"))["base"]
    dataset = build_datasets(cfg, use_cache=True, run_quality=False)["train"]
    y = torch.from_numpy(dataset.y).long()
    meta = identify_windows(dataset)
    speeds = sorted(meta.speed.unique())
    if len(speeds) != 4 or meta.file.nunique() != 20:
        raise ValueError("expected 4 source speeds and 20 distinct files")
    output.mkdir(parents=True, exist_ok=True)
    fold_features = {}
    for k, speed in enumerate(speeds):
        ckpt = ROOT / f"015/b/outputs_40/pipeline/oof/fold_{k}/stage_a_best.pt"
        cached = output / "fold_cache" / f"fold_{k}.pt"
        if cached.exists():
            item = torch.load(cached, map_location="cpu", weights_only=False)
            if float(item["held_speed"]) != float(speed) or item["meta"].file.tolist() != meta.file.tolist():
                raise ValueError("stale fold cache")
            fold_features[k] = item["features"]
        else:
            fold_features[k] = fold_feature_cache(dataset, ckpt, speed, cached, device)
    summary = []
    for name in heads.HEADS:
        prob = np.full((len(y), 2), np.nan)
        for k, speed in enumerate(speeds):
            held = (meta.speed.to_numpy() == speed)
            train = ~held
            x_fold = fold_features[k]
            model = fit_head(x_fold[train], y[train], name, epochs, device, k, max_steps=max_steps)
            prob[held] = score(model, x_fold[held], device)
            torch.save({"head": model.cpu().state_dict(), "name": name, "held_speed": float(speed)},
                       output / f"{name}_fold{k}.pt")
            model.to(device)
        group2 = np.isin(y.numpy(), [0, 3])
        truth = (y.numpy()[group2] == 3).astype(int)
        pred = prob[group2].argmax(1)
        row = {"head": name, "group2_macro_f1": float(f1_score(truth, pred, average="macro")),
               "group2_nll": float(log_loss(truth, prob[group2], labels=[0, 1])),
               "group2_accuracy": float((pred == truth).mean())}
        summary.append(row)
        pd.DataFrame({"sample_id": meta.sample_id, "file": meta.file, "speed": meta.speed, "y_true": y.numpy(),
                      "p_healthy": prob[:, 0], "p_root_crack": prob[:, 1]}).to_csv(
                          output / f"{name}_source_oof.csv", index=False)
        print(json.dumps(row), flush=True)
    pd.DataFrame(summary).to_csv(output / "pooling_comparison.csv", index=False)
    winner = min(summary, key=lambda r: (r["group2_nll"], -r["group2_macro_f1"]))["head"]
    x, cache_y, cache_meta = load_cache(cache)
    if not torch.equal(cache_y, y) or cache_meta.file.tolist() != meta.file.tolist():
        raise ValueError("full source feature cache mismatch")
    model = fit_head(x, y, winner, epochs, device, max_steps=max_steps)
    torch.save({"head": model.cpu().state_dict(), "name": winner}, output / "head2_full.pt")
    (output / "selection.json").write_text(json.dumps({"winner": winner, "selection": "source-speed OOF Group-2 NLL"}, indent=2), encoding="utf-8")
    winner_oof = pd.read_csv(output / f"{winner}_source_oof.csv")
    winner_oof.to_csv(output / "source_oof.csv", index=False)
    for split in ("calib", "test", "test_ood"):
        target_x, target_y, target_meta = load_cache(ROOT / f"015/b/outputs_40/pipeline/feature_cache/{split}.pt")
        target_prob = score(model.to(device), target_x, device)
        pd.DataFrame({"sample_id": target_meta.sample_id, "file": target_meta.file, "speed": target_meta.speed, "y_true": target_y.numpy(),
                      "p_healthy": target_prob[:, 0], "p_root_crack": target_prob[:, 1]}).to_csv(
                          output / f"{split}.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "015/b/outputs_40/pipeline/feature_cache/train.pt")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("outputs") / "run_300win" / "A")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, help="smoke only; cap batches per epoch")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; pass --device cpu only for a smoke test")
    run(args.cache, args.output, args.epochs, args.device, args.max_steps)


if __name__ == "__main__":
    main()

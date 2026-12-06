"""Export the complete CAResNet-UD B->C per-window contract.

Example:
    python scripts/export_ud_predictions.py \
      --checkpoint outputs/wt_ud/caresnet_ud_m5/seed0/best.pt \
      --split test --out outputs/wt_ud/m5_test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.config import resolve_device  # noqa: E402
from windgear.data.dataset import build_datasets, make_loader  # noqa: E402
from windgear.models.caresnet_ud import CAResNetUD  # noqa: E402
from windgear.train import load_model_from_checkpoint  # noqa: E402


@torch.no_grad()
def collect(model: CAResNetUD, loader, device: torch.device,
            mc_samples: int, aleatoric_samples: int) -> dict[str, np.ndarray]:
    model.eval()
    keys = [
        "logits_final", "logits_mean", "logvar", "logits_mc",
        "probabilities_mc", "probabilities_mean", "aleatoric_uncertainty",
        "epistemic_uncertainty", "total_uncertainty", "gate_weight",
    ]
    store: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    labels: list[np.ndarray] = []
    for x, y in loader:
        out = model.forward_with_uncertainty(
            x.to(device), mc_samples=mc_samples,
            aleatoric_samples=aleatoric_samples,
        )
        for key in keys:
            store[key].append(out[key].float().cpu().numpy())
        labels.append(y.numpy())
    arrays = {key: np.concatenate(parts) for key, parts in store.items()}
    arrays["true_label"] = np.concatenate(labels)
    return arrays


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", choices=["train", "calib", "test", "test_ood"],
                    default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mc-samples", type=int, default=20)
    ap.add_argument("--aleatoric-samples", type=int, default=8)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    if not isinstance(model, CAResNetUD):
        raise TypeError("checkpoint is not a CAResNet-UD M1--M5 model")
    cfg = ckpt["cfg"]
    datasets = build_datasets(cfg, run_quality=False)
    if args.split not in datasets:
        raise KeyError(f"split {args.split!r} is unavailable")
    ds = datasets[args.split]
    loader = make_loader(
        ds, int(cfg["eval"]["batch_size"]), shuffle=False,
        num_workers=int(cfg["eval"].get("num_workers", 0)),
    )
    arrays = collect(model, loader, device, args.mc_samples, args.aleatoric_samples)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)

    meta = ds.meta.reset_index(drop=True).copy()
    n = len(arrays["true_label"])
    if len(meta) != n:
        raise RuntimeError(f"metadata/output mismatch: {len(meta)} != {n}")
    meta["true_label"] = arrays["true_label"]
    meta["prediction"] = arrays["logits_final"].argmax(axis=1)
    meta["aleatoric_uncertainty"] = arrays["aleatoric_uncertainty"]
    meta["epistemic_uncertainty"] = arrays["epistemic_uncertainty"]
    meta["total_uncertainty"] = arrays["total_uncertainty"]
    meta["gate_weight"] = arrays["gate_weight"]
    for i, name in enumerate(cfg["data"]["class_names"]):
        meta[f"prob_{name}"] = arrays["probabilities_mean"][:, i]
        meta[f"logvar_{name}"] = arrays["logvar"][:, i]
    meta.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")

    manifest = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "split": args.split,
        "variant": model.variant,
        "num_classes": model.num_classes,
        "mc_samples": args.mc_samples,
        "aleatoric_samples": args.aleatoric_samples,
        "n_samples": n,
        "npz": str(out.with_suffix(".npz")),
        "csv": str(out.with_suffix(".csv")),
    }
    out.with_suffix(".json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

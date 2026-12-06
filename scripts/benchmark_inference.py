"""Measure deployment inference cost for the trained ablation checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from windgear.config import resolve_device  # noqa: E402
from windgear.data.dataset import build_datasets, make_loader  # noqa: E402
from windgear.models.caresnet_ud import CAResNetUD  # noqa: E402
from windgear.models import count_parameters  # noqa: E402
from windgear.train import load_model_from_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="outputs/wt_5class_ud")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="outputs/wt_5class_ud/benchmark.json")
    args = ap.parse_args()

    device = resolve_device(args.device)
    exp = ROOT / args.exp if not Path(args.exp).is_absolute() else Path(args.exp)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    models = args.models or sorted(p.name for p in exp.glob("caresnet*")
                                   if (p / f"seed{args.seed}" / "best.pt").exists())
    results = []
    datasets = None
    for name in models:
        ckpt = exp / name / f"seed{args.seed}" / "best.pt"
        if not ckpt.exists():
            print(f"skip {name}: no checkpoint")
            continue
        model, ckpt_obj = load_model_from_checkpoint(ckpt, device)
        cfg = ckpt_obj["cfg"]
        if datasets is None:
            datasets = build_datasets(cfg, run_quality=False)
        ds = datasets[args.split]
        loader = make_loader(ds, args.batch_size, False, 0)
        model.eval()
        # Warm-up (also materializes CUDA kernels).
        with torch.no_grad():
            for i, (x, _) in enumerate(loader):
                _ = model(x.to(device))
                if i >= 2:
                    break
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        n_windows = 0
        for _ in range(args.repeats):
            with torch.no_grad():
                t0 = time.perf_counter()
                for x, _ in loader:
                    _ = model(x.to(device))
                    n_windows += len(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
        total = min(times)
        n = len(ds)
        results.append({
            "model": name,
            "seed": args.seed,
            "split": args.split,
            "n_windows": n,
            "batch_size": args.batch_size,
            "n_params": int(count_parameters(model)),
            "variant": getattr(model, "variant", "caresnet"),
            "mc_samples": getattr(model, "eval_mc_samples", None),
            "aleatoric_samples": getattr(model, "eval_aleatoric_samples", None),
            "seconds_per_run": float(total),
            "ms_per_window": float(1000 * total / n),
            "windows_per_second": float(n / total),
            "device": str(device),
        })
        print(f"{name}: {n} windows, {total:.2f}s, {1000*total/n:.2f} ms/window")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()

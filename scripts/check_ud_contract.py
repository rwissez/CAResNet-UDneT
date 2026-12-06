"""Numerical contract check for a CAResNet-UD checkpoint (smoke-test gate).

Checks finite outputs, logvar range, uncertainty decomposition closure,
gate range and gradient finiteness on one real batch.  Does not train.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.config import resolve_device  # noqa: E402
from windgear.data.dataset import build_datasets, make_loader  # noqa: E402
from windgear.models.caresnet_ud import CAResNetUD  # noqa: E402
from windgear.models.losses import caresnet_ud_loss  # noqa: E402
from windgear.train import load_model_from_checkpoint  # noqa: E402


def _range(x: torch.Tensor) -> dict:
    v = x.detach().float().cpu()
    return {"min": float(v.min()), "max": float(v.max()),
            "mean": float(v.mean()), "finite": bool(torch.isfinite(v).all())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--mc-samples", type=int, default=20)
    ap.add_argument("--aleatoric-samples", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    if not isinstance(model, CAResNetUD):
        raise TypeError("checkpoint is not a CAResNet-UD model")
    cfg = ckpt["cfg"]
    datasets = build_datasets(cfg, run_quality=False)
    loader = make_loader(datasets[args.split], int(cfg["eval"]["batch_size"]),
                         False, 0)
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)
    model.train()
    out = model.forward_with_uncertainty(
        x, mc_samples=args.mc_samples, aleatoric_samples=args.aleatoric_samples)
    loss, parts = caresnet_ud_loss(
        out, y, use_aleatoric=model.uses_aleatoric, use_fem=model.uses_fem,
        lambda_aleatoric=float(cfg["model"]["ud"].get("lambda_aleatoric", 0.25)),
        lambda_feature=float(cfg["model"]["ud"].get("lambda_feature", 0.0)),
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    grad_norm = float(torch.sqrt(sum(g.float().pow(2).sum() for g in grads)))
    finite_grad = all(torch.isfinite(g).all() for g in grads)
    ua, ue, ut = (out["aleatoric_uncertainty"], out["epistemic_uncertainty"],
                  out["total_uncertainty"])
    gate = out["gate_weight"]
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "variant": model.variant,
        "batch_size": int(len(y)),
        "loss": float(loss.detach()),
        "loss_parts": {k: float(v) for k, v in parts.items()},
        "logits_final": _range(out["logits_final"]),
        "logvar": _range(out["logvar"]),
        "aleatoric": _range(ua),
        "epistemic": _range(ue),
        "total": _range(ut),
        "gate": _range(gate),
        "closure_max_abs": float((ua + ue - ut).abs().max()),
        "gradient_norm": grad_norm,
        "gradient_finite": bool(finite_grad),
        "n_grad_tensors": len(grads),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    assert report["logits_final"]["finite"] and report["logvar"]["finite"]
    assert report["aleatoric"]["finite"] and report["epistemic"]["finite"]
    assert report["total"]["finite"] and report["gate"]["finite"]
    assert report["gradient_finite"] and report["gradient_norm"] > 0
    assert report["closure_max_abs"] < 1e-4


if __name__ == "__main__":
    main()

"""Final test/OOD evaluation for experiment 003."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from staged_training import gate_statistics
from windgear.data.dataset import make_loader
from windgear.experiment import _plots, _save_json, _save_predictions
from windgear.models import build_model, count_parameters
from windgear.uncertainty.evaluator import (
    evaluate_split,
    fit_calibration,
    forward_logits,
    forward_logits_with_details,
)


def require_final_splits(metrics: dict) -> None:
    if not isinstance(metrics.get("test"), dict) or not isinstance(metrics.get("ood"), dict):
        raise ValueError("final metrics must contain test and ood blocks")
    if "V2" not in metrics["test"] or "V2" not in metrics["ood"]:
        raise ValueError("final metrics must contain test and ood V2 blocks")


def comparison_markdown(stage_a: dict, final: dict) -> str:
    require_final_splits(stage_a)
    require_final_splits(final)
    metrics = ("accuracy", "macro_f1", "ece", "aurc")
    lines = [
        "# Experiment 003 final comparison",
        "",
        "All values below come from the independent test and OOD splits; no calibration-split score is substituted.",
        "",
        "| model | split | accuracy | macro-F1 | ECE | AURC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, payload in (("Stage A CAResNet", stage_a), ("Stage D staged UDNet", final)):
        for split in ("test", "ood"):
            block = payload[split]["V2"]
            values = " | ".join(f"{float(block[key]):.4f}" for key in metrics)
            lines.append(f"| {label} | {split} | {values} |")
    delta_test = final["test"]["V2"]["macro_f1"] - stage_a["test"]["V2"]["macro_f1"]
    delta_ood = final["ood"]["V2"]["macro_f1"] - stage_a["ood"]["V2"]["macro_f1"]
    lines.extend([
        "",
        f"- Stage D minus Stage A test macro-F1: {delta_test:+.4f}",
        f"- Stage D minus Stage A OOD macro-F1: {delta_ood:+.4f}",
        f"- Acceptance rule (both deltas > 0): {'PASS' if delta_test > 0 and delta_ood > 0 else 'FAIL'}",
    ])
    return "\n".join(lines) + "\n"


def _evaluate_one(model: torch.nn.Module, cfg: dict, datasets: dict,
                  device: torch.device, out_dir: Path, prefix: str) -> dict:
    batch_size = int(cfg["eval"]["batch_size"])
    workers = int(cfg["eval"]["num_workers"])
    calib_loader = make_loader(datasets["calib"], batch_size, False, workers)
    test_loader = make_loader(datasets["test"], batch_size, False, workers)
    ood_loader = make_loader(datasets["test_ood"], batch_size, False, workers)
    detailed = hasattr(model, "forward_with_details")
    if detailed:
        calib_logits, calib_y, _ = forward_logits_with_details(model, calib_loader, device)
        test_logits, test_y, test_details = forward_logits_with_details(model, test_loader, device)
        ood_logits, ood_y, ood_details = forward_logits_with_details(model, ood_loader, device)
    else:
        calib_logits, calib_y = forward_logits(model, calib_loader, device)
        test_logits, test_y = forward_logits(model, test_loader, device)
        ood_logits, ood_y = forward_logits(model, ood_loader, device)
        test_details, ood_details = {}, {}
    context = fit_calibration(calib_logits, calib_y, cfg)
    test = evaluate_split(test_logits, test_y, cfg, context)
    ood = evaluate_split(ood_logits, ood_y, cfg, context)
    names = cfg["data"]["class_names"]
    suffix = f"_{prefix}" if prefix else ""
    _save_predictions(
        test, datasets["test"].meta.reset_index(drop=True), names,
        out_dir / f"predictions{suffix}.csv", test_details,
    )
    _save_predictions(
        ood, datasets["test_ood"].meta.reset_index(drop=True), names,
        out_dir / f"predictions{suffix}_ood.csv", ood_details,
    )
    _plots(test, test_logits, test_y, cfg, out_dir, suffix=suffix,
           title_suffix=f" ({prefix or 'Stage D'})")
    _plots(ood, ood_logits, ood_y, cfg, out_dir, suffix=f"{suffix}_ood",
           title_suffix=f" ({prefix or 'Stage D'} cross-condition)")
    gate = {
        "test": gate_statistics(test_details.get("diagnosis_raw_weight", np.array([]))),
        "ood": gate_statistics(ood_details.get("diagnosis_raw_weight", np.array([]))),
    }
    return {
        "temperature": context["temperature"],
        "test": {"V0": test["V0"], "V2": test["V2"],
                 "selective": test["selective"], "per_class": test["per_class"]},
        "ood": {"V0": ood["V0"], "V2": ood["V2"],
                "selective": ood["selective"], "per_class": ood["per_class"]},
        "gate": gate,
        "n_params": int(count_parameters(model)),
    }


def evaluate_final(model: torch.nn.Module, cfg: dict, datasets: dict,
                   device: torch.device, out_dir: str | Path, seed: int) -> dict:
    out_dir = Path(out_dir)
    final = {"model": "udnet_caresnet_staged", "seed": seed,
             **_evaluate_one(model, cfg, datasets, device, out_dir, "")}
    require_final_splits(final)
    _save_json(final, out_dir / "metrics.json")

    stage_a = build_model(
        "caresnet", in_channels=int(cfg["model"]["in_channels"]),
        num_classes=int(cfg["model"]["num_classes"]),
        dropout=float(cfg["model"]["dropout"]),
        width_mult=float(cfg["model"]["width_mult"]), head="flatten",
        length=int(cfg["data"]["window_length"]),
    ).to(device)
    payload = torch.load(out_dir / "stage_a_best.pt", map_location=device, weights_only=False)
    stage_a.load_state_dict(payload["state_dict"])
    stage_a_metrics = {"model": "caresnet_fair", "seed": seed,
                       **_evaluate_one(stage_a, cfg, datasets, device, out_dir, "stage_a")}
    require_final_splits(stage_a_metrics)
    _save_json(stage_a_metrics, out_dir / "stage_a_metrics.json")
    (out_dir / "comparison.md").write_text(
        comparison_markdown(stage_a_metrics, final), encoding="utf-8"
    )
    print(
        f"Final test acc={final['test']['V2']['accuracy']:.4f} "
        f"F1={final['test']['V2']['macro_f1']:.4f} | "
        f"OOD acc={final['ood']['V2']['accuracy']:.4f} "
        f"F1={final['ood']['V2']['macro_f1']:.4f}",
        flush=True,
    )
    return final


__all__ = ["require_final_splits", "comparison_markdown", "evaluate_final"]

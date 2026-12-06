"""Fair file-level window-scale experiment; select on calib before final test."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "003"))

from staged_training import run_stage
from evaluate import _evaluate_one
from windgear.config import load_config, resolve_device, set_seed
from windgear.data.dataset import build_datasets, make_loader
from windgear.models import build_model


def file_level_results(path: Path, class_names: list[str]) -> list[dict]:
    frame = pd.read_csv(path)
    probability_columns = [f"p_{name}" for name in class_names]
    rows = []
    for file_name, group in frame.groupby("file"):
        scores = group[probability_columns].mean().to_numpy()
        predicted = class_names[int(scores.argmax())]
        actual = str(group["y_true_name"].iloc[0])
        if group["y_true_name"].nunique() != 1:
            raise ValueError(f"file contains multiple class labels: {file_name}")
        rows.append({"file": str(file_name), "class": actual,
                     "predicted": predicted, "correct": actual == predicted,
                     "windows": int(len(group))})
    return rows


def run(config_path: Path, device_name: str, smoke: bool = False) -> dict:
    experiment = json.loads(config_path.read_text(encoding="utf-8"))
    base = load_config((config_path.parent / experiment["base_config"]).resolve())
    output = (config_path.parent / experiment["output_dir"]).resolve()
    if smoke:
        output = output.parent / "scale_smoke"
        base["data"]["max_windows_per_file"] = 2
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_name)
    seed = int(experiment["seed"])
    lengths = [int(x) for x in experiment["lengths"]]
    if len(lengths) != len(set(lengths)) or any(x < 2048 or x % 64 for x in lengths):
        raise ValueError("lengths must be distinct multiples of 64 and >= 2048")
    results = []
    for length in lengths:
        set_seed(seed)
        cfg = json.loads(json.dumps(base))
        cfg["data"]["window_length"] = length
        cfg["data"]["window_stride"] = length // 2
        cfg["model"]["name"] = "caresnet"
        stage = dict(experiment["train"])
        if smoke:
            stage["epochs"] = stage["patience"] = 1
        datasets = build_datasets(cfg, run_quality=False)
        groups = {split: set(dataset.meta["file"].astype(str))
                  for split, dataset in datasets.items()}
        for a in groups:
            for b in groups:
                if a != b and groups[a] & groups[b]:
                    raise ValueError(f"source file crosses {a}/{b}")
        run_dir = output / str(length)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "resolved_config.json").write_text(
            json.dumps({"experiment": experiment, "base": cfg, "smoke": smoke}, indent=2), encoding="utf-8")
        model = build_model("caresnet", in_channels=1, num_classes=5,
                            dropout=0.0, width_mult=1.0, head="flatten", length=length).to(device)
        train = make_loader(datasets["train"], int(stage["batch_size"]), True, 0, seed=seed)
        calib = make_loader(datasets["calib"], int(stage["batch_size"]), False, 0)
        outcome, _ = run_stage(model, "caresnet", "A", train, calib, device, stage,
                               {"base": cfg, "experiment": experiment}, run_dir, [], 0)
        results.append({"length": length, "best_epoch": outcome.best_epoch,
                        "calib_macro_f1": outcome.best_val, "epochs_run": outcome.epochs_run})
    # Model selection uses calib only. Test/OOD are evaluated once for the winner.
    winner = max(results, key=lambda x: (x["calib_macro_f1"], -x["length"]))
    length = winner["length"]
    cfg = load_config((config_path.parent / experiment["base_config"]).resolve())
    cfg["data"]["window_length"] = length
    cfg["data"]["window_stride"] = length // 2
    if smoke:
        cfg["data"]["max_windows_per_file"] = 2
    datasets = build_datasets(cfg, run_quality=False)
    model = build_model("caresnet", in_channels=1, num_classes=5,
                        dropout=0.0, width_mult=1.0, head="flatten", length=length).to(device)
    payload = torch.load(output / str(length) / "stage_a_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    final = _evaluate_one(model, cfg, datasets, device, output / str(length), "selected")
    summary = {"scale_selection": results, "selected_length": length,
               "selection_metric": "calib_macro_f1", "smoke": smoke,
               "selected_test": final["test"], "selected_ood": final["ood"],
               "file_level_test": file_level_results(output / str(length) / "predictions_selected.csv",
                                                      cfg["data"]["class_names"]),
               "file_level_ood": file_level_results(output / str(length) / "predictions_selected_ood.csv",
                                                     cfg["data"]["class_names"])}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Selected length={length} by calib macro-F1; final Test/OOD in {output / str(length)}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "scale_config.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.config.resolve(), args.device, args.smoke)

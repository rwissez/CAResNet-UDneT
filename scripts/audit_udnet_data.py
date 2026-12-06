"""Read-only audit for the final UDNet-CAResNet training run."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.config import load_config  # noqa: E402
from windgear.data.dataset import scan_recordings  # noqa: E402
from windgear.models import build_model, count_parameters  # noqa: E402


def audit_project(cfg: dict, project_root: Path = ROOT,
                  run_forward: bool = True) -> dict:
    data_cfg = cfg["data"]
    root = Path(data_cfg["root"])
    if not root.is_absolute():
        root = project_root / root
    recordings = scan_recordings(root, data_cfg["layout"], data_cfg["class_names"])
    by_split = Counter(str(r.split) for r in recordings)
    by_class = Counter(r.cls for r in recordings)
    by_condition_speed = Counter(f"{r.split}|c{r.condition}|s{r.speed:g}"
                                 for r in recordings if r.speed is not None)
    result = {
        "data_root": str(root.resolve()),
        "files_total": len(recordings),
        "files_by_split": dict(sorted(by_split.items())),
        "files_by_class": dict(sorted(by_class.items())),
        "condition_speed_inventory": dict(sorted(by_condition_speed.items())),
        "train_files_used_by_final_model": int(by_split.get("train", 0)),
        "normalization": data_cfg["normalize"],
        "window_length": int(data_cfg["window_length"]),
        "window_stride": int(data_cfg["window_stride"]),
        "model": cfg["model"]["name"],
    }
    if run_forward:
        model = build_model(
            cfg["model"]["name"],
            in_channels=int(cfg["model"]["in_channels"]),
            num_classes=int(cfg["model"]["num_classes"]),
            length=int(data_cfg["window_length"]),
            ud_config=cfg["model"].get("ud"),
        ).eval()
        result["trainable_parameters"] = count_parameters(model)
        with torch.no_grad():
            logits = model(torch.zeros(
                1, int(cfg["model"]["in_channels"]), int(data_cfg["window_length"])
            ))
        result["forward_shape"] = list(logits.shape)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/wt_5class_udnet_caresnet.json")
    parser.add_argument("--skip-forward", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    print(json.dumps(audit_project(cfg, run_forward=not args.skip_forward),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

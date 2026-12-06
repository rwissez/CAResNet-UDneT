"""Command-line entry point for the isolated experiment 003."""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import torch


EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from staged_training import run_stage
from windgear.config import load_config, resolve_device, set_seed
from windgear.data.dataset import build_datasets, make_loader, make_paired_loader
from windgear.models import build_model


def load_experiment_config(path: str | Path) -> tuple[dict, dict, Path]:
    path = Path(path).resolve()
    experiment = json.loads(path.read_text(encoding="utf-8"))
    base_path = (path.parent / experiment["base_config"]).resolve()
    base = load_config(base_path)
    output = (path.parent / experiment["output_dir"]).resolve()
    return experiment, base, output


def apply_smoke_overrides(experiment: dict, base: dict) -> None:
    base["data"]["max_windows_per_file"] = 2
    base["train"]["batch_size"] = 2
    base["eval"]["batch_size"] = 2
    base["model"]["ud"]["train_mc_samples"] = 1
    base["model"]["ud"]["val_mc_samples"] = 1
    base["model"]["ud"]["eval_mc_samples"] = 1
    for stage in experiment["stages"].values():
        stage["epochs"] = 1
        stage["patience"] = 1


def transfer_caresnet_weights(source: torch.nn.Module,
                              target: torch.nn.Module) -> None:
    target.classifier.load_state_dict(source.state_dict())  # type: ignore[attr-defined]


def _build_udnet(cfg: dict) -> torch.nn.Module:
    model_cfg = cfg["model"]
    return build_model(
        "udnet_caresnet",
        in_channels=int(model_cfg["in_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        dropout=float(model_cfg["dropout"]),
        width_mult=float(model_cfg["width_mult"]),
        head=str(model_cfg["head"]),
        length=int(cfg["data"]["window_length"]),
        ud_config=model_cfg.get("ud"),
    )


def run_experiment_003(config_path: str | Path, device_name: str,
                       seed: int | None = None, smoke: bool = False) -> Path:
    experiment, cfg, out_dir = load_experiment_config(config_path)
    if seed is None:
        seed = int(experiment.get("seed", 0))
    if smoke:
        apply_smoke_overrides(experiment, cfg)
        out_dir = out_dir.parent / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_experiment.json").write_text(
        json.dumps({"experiment": experiment, "base": cfg}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    device = resolve_device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    set_seed(seed)
    datasets = build_datasets(cfg, run_quality=False)
    batch_size = int(cfg["train"]["batch_size"])
    workers = int(cfg["data"]["num_workers"])
    clean_train = make_loader(datasets["train"], batch_size, True, workers, seed=seed)
    paired_train = make_paired_loader(
        datasets["train"], batch_size, True,
        corruption=cfg["model"]["ud"].get("corruption"),
        num_workers=workers, seed=seed,
    )
    calib_loader = make_loader(datasets["calib"], batch_size, False, workers)
    history: list[dict] = []
    global_epoch = 0
    results = []
    checkpoint_cfg = {"experiment": experiment, "base": cfg}

    print("\n=== Stage A: fair CAResNet baseline (all 10 training files) ===", flush=True)
    stage_a = build_model(
        "caresnet", in_channels=int(cfg["model"]["in_channels"]),
        num_classes=int(cfg["model"]["num_classes"]),
        dropout=float(cfg["model"]["dropout"]),
        width_mult=float(cfg["model"]["width_mult"]), head="flatten",
        length=int(cfg["data"]["window_length"]),
    ).to(device)
    result, global_epoch = run_stage(
        stage_a, "caresnet", "A", clean_train, calib_loader, device,
        experiment["stages"]["A"], checkpoint_cfg, out_dir, history, global_epoch,
    )
    results.append(result)

    print("\n=== Stage B: reconstruction pretraining (classifier frozen) ===", flush=True)
    model = _build_udnet(cfg).to(device)
    transfer_caresnet_weights(stage_a, model)
    likelihood = str(cfg["model"]["ud"].get("likelihood", "laplace"))
    weights = dict(cfg["model"]["ud"].get("loss_weights", {}))
    result, global_epoch = run_stage(
        model, "udnet_caresnet", "B", paired_train, calib_loader, device,
        experiment["stages"]["B"], checkpoint_cfg, out_dir, history, global_epoch,
        likelihood, weights,
    )
    results.append(result)

    print("\n=== Stage C: diagnosis gate training (backbone and UDL frozen) ===", flush=True)
    result, global_epoch = run_stage(
        model, "udnet_caresnet", "C", paired_train, calib_loader, device,
        experiment["stages"]["C"], checkpoint_cfg, out_dir, history, global_epoch,
        likelihood, weights,
    )
    results.append(result)

    print("\n=== Stage D: differential-LR joint fine-tuning ===", flush=True)
    result, global_epoch = run_stage(
        model, "udnet_caresnet", "D", paired_train, calib_loader, device,
        experiment["stages"]["D"], checkpoint_cfg, out_dir, history, global_epoch,
        likelihood, weights,
    )
    results.append(result)
    (out_dir / "stage_summary.json").write_text(
        json.dumps([
            {"stage": r.stage, "checkpoint": str(r.checkpoint),
             "best_epoch": r.best_epoch, "best_val": r.best_val,
             "epochs_run": r.epochs_run, "seconds": r.seconds}
            for r in results
        ], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    from evaluate import evaluate_final
    evaluate_final(model, cfg, datasets, device, out_dir, seed)
    print(f"\nExperiment 003 complete: {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 003 staged training")
    parser.add_argument("--config", default=str(EXP_DIR / "config.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    run_experiment_003(args.config, args.device, args.seed, args.smoke)


if __name__ == "__main__":
    main()

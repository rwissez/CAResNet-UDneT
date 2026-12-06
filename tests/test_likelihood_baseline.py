import json
from pathlib import Path

import pandas as pd

from scripts.build_likelihood_baseline import build_baseline
from windgear.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def _metric(path: Path, model: str, acc: float, ood_acc: float) -> None:
    payload = {
        "model": model, "seed": 0, "n_params": 10,
        "train": {"best_epoch": 2, "epochs_run": 4},
        "test": {"V2": {"accuracy": acc, "macro_f1": acc - 0.1,
                           "ece": 0.1, "nll": 1.0, "aurc": 0.2},
                 "selective": {"coverage": 0.8, "selective_risk": 0.1}},
        "ood": {"V2": {"accuracy": ood_acc, "macro_f1": ood_acc - 0.1,
                          "ece": 0.2, "nll": 2.0, "aurc": 0.3},
                "selective": {"coverage": 0.7, "selective_risk": 0.2}},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_laplace_config_changes_only_declared_experiment_identity_and_likelihood():
    gaussian = load_config(ROOT / "configs" / "wt_5class_udnet_caresnet.json")
    laplace = load_config(ROOT / "configs" / "wt_5class_udnet_caresnet_laplace.json")
    assert gaussian["model"]["ud"]["likelihood"] == "gaussian"
    assert laplace["model"]["ud"]["likelihood"] == "laplace"
    gaussian["project"] = laplace["project"]
    gaussian["model"]["ud"]["likelihood"] = "laplace"
    assert gaussian == laplace


def test_baseline_builder_writes_csv_and_markdown(tmp_path: Path):
    legacy, gaussian, laplace = (tmp_path / name for name in ("m0.json", "g.json", "l.json"))
    _metric(legacy, "caresnet", 0.60, 0.50)
    _metric(gaussian, "udnet_caresnet", 0.70, 0.45)
    _metric(laplace, "udnet_caresnet", 0.72, 0.55)
    csv_path, md_path = build_baseline(legacy, gaussian, laplace, tmp_path / "report")
    table = pd.read_csv(csv_path)
    assert table["variant"].tolist() == ["legacy_caresnet", "gaussian", "laplace"]
    assert table.loc[2, "test_accuracy"] == 0.72
    assert "not a fully controlled baseline" in md_path.read_text(encoding="utf-8")


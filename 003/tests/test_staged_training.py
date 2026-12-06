from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(ROOT))

from staged_training import (
    configure_stage,
    gate_statistics,
    optimizer_groups,
    parameter_delta_report,
    plot_live_history,
    save_checkpoint_atomic,
    stage_loss,
    write_history,
)
from windgear.models import build_model


def _udnet():
    return build_model(
        "udnet_caresnet", in_channels=1, num_classes=5, length=2048,
        ud_config={
            "feature_channels": 8,
            "num_udl_layers": 1,
            "fem_heads": 2,
            "train_mc_samples": 1,
            "eval_mc_samples": 1,
            "likelihood": "laplace",
        },
    )


def _trainable(model):
    return {name for name, parameter in model.named_parameters() if parameter.requires_grad}


def test_stage_a_trains_all_parameters_of_plain_caresnet():
    model = build_model("caresnet", length=2048)
    names = configure_stage(model, "A")
    assert set(names) == {name for name, _ in model.named_parameters()}
    assert set(names) == _trainable(model)


def test_stage_b_trains_only_reconstruction_modules():
    model = _udnet()
    configure_stage(model, "B")
    names = _trainable(model)
    assert names
    assert all(name.startswith(("input_projection.", "udl_layers.", "output_projection.")) for name in names)
    assert not any(name.startswith(("classifier.", "diagnosis_gate.")) for name in names)


def test_stage_c_trains_only_diagnosis_gate():
    model = _udnet()
    configure_stage(model, "C")
    assert _trainable(model) == {"diagnosis_gate.raw_scale", "diagnosis_gate.bias"}


def test_stage_d_trains_everything_with_two_learning_rates():
    model = _udnet()
    configure_stage(model, "D")
    cfg = {"classifier_lr": 1e-5, "ud_lr": 5e-5, "weight_decay": 1e-4}
    groups = optimizer_groups(model, "D", cfg)
    assert _trainable(model) == {name for name, _ in model.named_parameters()}
    assert {group["name"] for group in groups} == {"classifier", "ud_and_gate"}
    assert {group["lr"] for group in groups} == {1e-5, 5e-5}
    grouped = {id(p) for group in groups for p in group["params"]}
    assert grouped == {id(p) for p in model.parameters() if p.requires_grad}


def test_gate_statistics_reports_finite_distribution_summary():
    stats = gate_statistics(np.array([0.2, 0.4, 0.8], dtype=np.float32))
    assert stats["gate_mean"] == pytest.approx(0.46666667)
    assert stats["gate_std"] == pytest.approx(np.std([0.2, 0.4, 0.8]))
    assert stats["gate_p05"] == pytest.approx(0.22)
    assert stats["gate_p50"] == pytest.approx(0.4)
    assert stats["gate_p95"] == pytest.approx(0.76)
    assert all(np.isfinite(value) for value in stats.values())


def _fake_outputs(batch: int = 2):
    import torch

    clean = torch.zeros(batch, 1, 16)
    return {
        "logits": torch.tensor([[2.0, 0.0], [0.0, 2.0]], requires_grad=True),
        "reconstruction": torch.ones_like(clean, requires_grad=True),
        "layer_details": [{
            "reconstruction": torch.ones_like(clean, requires_grad=True),
            "log_aleatoric_scale": torch.zeros_like(clean, requires_grad=True),
        }],
    }, clean, torch.tensor([0, 1])


def test_stage_b_loss_ignores_classification_logits():
    outputs, clean, labels = _fake_outputs()
    first, _ = stage_loss("B", outputs, clean, labels, "laplace", {})
    changed = dict(outputs)
    changed["logits"] = -outputs["logits"] * 100
    second, _ = stage_loss("B", changed, clean, labels, "laplace", {})
    assert first.item() == pytest.approx(second.item())


def test_stage_c_loss_ignores_reconstruction_values():
    outputs, clean, labels = _fake_outputs()
    first, _ = stage_loss("C", outputs, clean, labels, "laplace", {})
    changed = dict(outputs)
    changed["reconstruction"] = outputs["reconstruction"] * 1000
    second, _ = stage_loss("C", changed, clean, labels, "laplace", {})
    assert first.item() == pytest.approx(second.item())


def test_atomic_checkpoint_contains_stage_and_is_loadable(tmp_path):
    import torch

    model = _udnet()
    path = tmp_path / "best.pt"
    save_checkpoint_atomic(path, model, "udnet_caresnet", "C", {"x": 1}, 3, 0.75)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["stage"] == "C"
    assert payload["best_epoch"] == 3
    assert payload["best_val"] == pytest.approx(0.75)
    assert not path.with_suffix(".pt.tmp").exists()


def test_checkpoint_uses_parent_compatible_model_metadata(tmp_path):
    import torch

    model = _udnet()
    base = {
        "model": {"in_channels": 1, "num_classes": 5},
        "data": {"class_names": ["a", "b", "c", "d", "e"]},
    }
    path = tmp_path / "best.pt"
    save_checkpoint_atomic(
        path, model, "udnet_caresnet", "D",
        {"experiment": {"seed": 0}, "base": base}, 4, 0.8,
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["cfg"] == base
    assert payload["in_channels"] == 1
    assert payload["num_classes"] == 5
    assert payload["class_names"] == ["a", "b", "c", "d", "e"]


def test_parameter_delta_report_identifies_changed_and_frozen_parameters():
    import torch

    model = _udnet()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with torch.no_grad():
        model.diagnosis_gate.bias.add_(1.0)
    report = parameter_delta_report(model, before)
    assert report["diagnosis_gate.bias"] == pytest.approx(1.0)
    assert report["diagnosis_gate.raw_scale"] == pytest.approx(0.0)


def test_history_csv_and_live_plot_are_written(tmp_path):
    history = [
        {"global_epoch": 1, "stage": "A", "train_loss": 1.0, "val_loss": 1.2,
         "val_macro_f1": 0.4, "gate_mean": 0.0, "gate_std": 0.0},
        {"global_epoch": 2, "stage": "B", "train_loss": 0.8, "val_loss": 1.1,
         "val_macro_f1": 0.5, "gate_mean": 0.8, "gate_std": 0.1},
    ]
    csv_path = tmp_path / "history.csv"
    png_path = tmp_path / "fig_training_live.png"
    write_history(history, csv_path)
    plot_live_history(history, png_path)
    assert csv_path.exists() and csv_path.stat().st_size > 20
    assert png_path.exists() and png_path.stat().st_size > 100


def test_experiment_config_resolves_base_and_output_relative_to_003():
    from train_staged import load_experiment_config

    exp_cfg, base_cfg, output = load_experiment_config(EXP_DIR / "config.json")
    assert exp_cfg["stages"]["D"]["classifier_lr"] == pytest.approx(1e-5)
    assert base_cfg["model"]["ud"]["likelihood"] == "laplace"
    assert output == EXP_DIR / "outputs" / "seed0"


def test_smoke_overrides_reduce_every_stage_and_dataset_size():
    from train_staged import apply_smoke_overrides, load_experiment_config

    exp_cfg, base_cfg, _ = load_experiment_config(EXP_DIR / "config.json")
    apply_smoke_overrides(exp_cfg, base_cfg)
    assert base_cfg["data"]["max_windows_per_file"] == 2
    assert base_cfg["train"]["batch_size"] == 2
    assert all(stage["epochs"] == 1 for stage in exp_cfg["stages"].values())
    assert base_cfg["model"]["ud"]["train_mc_samples"] == 1


def test_stage_a_weights_are_loaded_into_udnet_classifier():
    import torch
    from train_staged import transfer_caresnet_weights

    source = build_model("caresnet", length=2048)
    target = _udnet()
    with torch.no_grad():
        source.fc.bias.fill_(0.321)
    transfer_caresnet_weights(source, target)
    assert torch.allclose(target.classifier.fc.bias, source.fc.bias)
    assert torch.allclose(target.classifier.stem[0].conv.weight, source.stem[0].conv.weight)


def test_final_metrics_contract_requires_test_and_ood():
    from evaluate import require_final_splits

    require_final_splits({"test": {"V2": {}}, "ood": {"V2": {}}})
    with pytest.raises(ValueError, match="test and ood"):
        require_final_splits({"test": {"V2": {}}, "calib": {"V2": {}}})


def test_comparison_markdown_uses_only_final_test_and_ood_metrics():
    from evaluate import comparison_markdown

    stage_a = {
        "test": {"V2": {"accuracy": 0.60, "macro_f1": 0.50, "ece": 0.10, "aurc": 0.20}},
        "ood": {"V2": {"accuracy": 0.40, "macro_f1": 0.30, "ece": 0.20, "aurc": 0.40}},
    }
    final = {
        "test": {"V2": {"accuracy": 0.70, "macro_f1": 0.60, "ece": 0.08, "aurc": 0.15}},
        "ood": {"V2": {"accuracy": 0.50, "macro_f1": 0.40, "ece": 0.18, "aurc": 0.30}},
        "calib": {"V2": {"accuracy": 0.99}},
    }
    text = comparison_markdown(stage_a, final)
    assert "0.7000" in text and "0.5000" in text
    assert "0.9900" not in text
    assert "Stage A" in text and "Stage D" in text

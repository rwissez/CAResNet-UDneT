import numpy as np
import pandas as pd
import torch

from windgear.config import load_config
from windgear.data.windowing import WindowedSet
from windgear.models.udnet_caresnet import UDNetCAResNet
from windgear.models.udnet_losses import (
    gaussian_heteroscedastic_nll,
    laplace_heteroscedastic_nll,
    udnet_caresnet_loss,
)
from windgear.train import load_model_from_checkpoint, train_model


def test_gaussian_and_laplace_nll_match_hand_computed_zero_error():
    target = torch.zeros(1, 1, 2)
    mean = torch.zeros_like(target)
    logvar = torch.full_like(target, 2.0)
    assert torch.allclose(gaussian_heteroscedastic_nll(mean, logvar, target), torch.tensor(1.0))
    log_scale = torch.full_like(target, 1.0)
    assert torch.allclose(laplace_heteroscedastic_nll(mean, log_scale, target), torch.tensor(1.0))


def test_joint_loss_is_finite_and_backpropagates_through_reconstruction_and_classifier():
    model = UDNetCAResNet(
        length=64, feature_channels=8, num_udl_layers=1,
        fem_heads=2, train_mc_samples=2, eval_mc_samples=2,
    )
    noisy = torch.randn(2, 1, 64)
    clean = torch.randn(2, 1, 64)
    target = torch.tensor([0, 4])
    outputs = model.forward_with_details(noisy, mc_samples=2)
    loss, parts = udnet_caresnet_loss(outputs, clean, target, likelihood="gaussian")
    loss.backward()
    assert torch.isfinite(loss)
    assert set(parts) >= {"loss", "classification", "reconstruction_nll", "spectral"}
    assert model.output_projection.weight.grad is not None
    assert model.classifier.fc.weight.grad is not None


def test_reconstruction_nll_deeply_supervises_uem_intermediate_predictions():
    clean = torch.zeros(1, 1, 4)
    outputs = {
        "logits": torch.zeros(1, 5),
        "reconstruction": clean.clone(),
        "log_aleatoric_var": torch.zeros_like(clean),
        "layer_details": [{
            "reconstruction": torch.ones_like(clean),
            "log_aleatoric_var": torch.zeros_like(clean),
        }],
    }
    loss, parts = udnet_caresnet_loss(
        outputs, clean, torch.tensor([0]), likelihood="gaussian",
        weights={"classification": 0.0, "nll": 1.0, "time": 0.0, "spectral": 0.0},
    )
    assert torch.allclose(loss, torch.tensor(0.5))
    assert torch.allclose(parts["reconstruction_nll"], torch.tensor(0.5))


def test_laplace_joint_loss_uses_log_scale_without_gaussian_conversion():
    clean = torch.zeros(1, 1, 4)
    log_b = torch.full_like(clean, torch.log(torch.tensor(2.0)))
    outputs = {
        "logits": torch.zeros(1, 5),
        "reconstruction": clean.clone(),
        "layer_details": [{
            "reconstruction": clean.clone(),
            "log_aleatoric_scale": log_b,
        }],
    }
    loss, _ = udnet_caresnet_loss(
        outputs, clean, torch.tensor([0]), likelihood="laplace",
        weights={"classification": 0.0, "nll": 1.0, "time": 0.0, "spectral": 0.0},
    )
    assert torch.allclose(loss, torch.log(torch.tensor(2.0)))


def _dataset(split: str, seed: int) -> WindowedSet:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(10, 1, 64)).astype(np.float32)
    y = np.arange(10, dtype=np.int64) % 5
    meta = pd.DataFrame({
        "group": [f"{split}-{i // 2}" for i in range(10)],
        "class": [["healthy", "broken", "missing_tooth", "root_crack", "wear"][v] for v in y],
    })
    return WindowedSet(x, y, meta, split=split)


def test_train_model_runs_one_epoch_with_paired_batches_and_reloads_checkpoint(tmp_path):
    cfg = load_config()
    cfg["data"].update({"window_length": 64, "num_workers": 0})
    cfg["model"].update({"in_channels": 1, "num_classes": 5, "head": "flatten"})
    cfg["model"]["ud"] = {
        "feature_channels": 8, "num_udl_layers": 1, "fem_heads": 2,
        "mask_prob": 0.1, "train_mc_samples": 2, "val_mc_samples": 2,
        "eval_mc_samples": 2, "attn_dropout": 0.0,
        "likelihood": "gaussian",
        "loss_weights": {"classification": 1.0, "nll": 0.2, "time": 0.1, "spectral": 0.05},
        "corruption": {"probability": 1.0, "gaussian_std": [0.01, 0.02]},
    }
    cfg["train"].update({
        "epochs": 1, "batch_size": 5, "lr": 1e-3,
        "warmup_epochs": 0, "early_stop_patience": 2, "amp": False,
    })
    result = train_model(
        "udnet_caresnet", _dataset("train", 1), _dataset("calib", 2),
        cfg, torch.device("cpu"), tmp_path, seed=0, verbose=True,
    )
    assert result.epochs_run == 1
    model, checkpoint = load_model_from_checkpoint(result.checkpoint, torch.device("cpu"))
    assert isinstance(model, UDNetCAResNet)
    assert checkpoint["model_name"] == "udnet_caresnet"
    assert model(torch.randn(2, 1, 64)).shape == (2, 5)
    assert set(result.history[0]) >= {
        "train_classification_loss", "train_reconstruction_nll",
        "train_time_loss", "train_spectral_loss",
    }
    assert (tmp_path / "fig_training_live.png").exists()
    assert (tmp_path / "history.csv").exists()


from pathlib import Path

from windgear.plotting import plot_training_progress
from windgear.train import format_training_postfix


def test_training_postfix_reports_named_running_averages():
    postfix = format_training_postfix(
        {
            "loss": 20.0,
            "classification": 12.0,
            "reconstruction_nll": 4.0,
            "time": 2.0,
            "spectral": 1.0,
        },
        n_seen=10,
        correct=7,
        lr=1e-4,
    )
    assert postfix == {
        "loss": "2.0000", "cls": "1.2000", "nll": "0.4000",
        "time": "0.2000", "spec": "0.1000", "acc": "70.00%",
        "lr": "1.00e-04",
    }


def test_live_training_chart_renders_partial_history(tmp_path: Path):
    history = [
        {
            "epoch": 1,
            "train_loss": 2.0,
            "train_classification_loss": 1.4,
            "train_reconstruction_nll": 0.5,
            "train_time_loss": 0.3,
            "train_spectral_loss": 0.2,
            "train_accuracy": 0.45,
            "val_loss": 1.6,
            "val_accuracy": 0.52,
            "val_macro_f1": 0.48,
            "lr": 1e-4,
        }
    ]
    target = tmp_path / "fig_training_live.png"
    plot_training_progress(history, target)
    assert target.exists()
    assert target.stat().st_size > 1000

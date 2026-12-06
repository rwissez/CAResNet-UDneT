import numpy as np
import pandas as pd
import torch

from windgear.data.corruption import CorruptionConfig, inject_external_noise
from windgear.data.dataset import PairedWindowTensorDataset, make_paired_loader
from windgear.data.windowing import WindowedSet


def _tiny_set() -> WindowedSet:
    x = np.linspace(-1.0, 1.0, 2 * 1 * 64, dtype=np.float32).reshape(2, 1, 64)
    y = np.array([1, 3], dtype=np.int64)
    meta = pd.DataFrame({"group": ["a", "b"], "class": ["broken", "root_crack"]})
    return WindowedSet(x, y, meta, ["healthy", "broken", "missing_tooth", "root_crack", "wear"], "train")


def test_external_corruption_is_seeded_finite_and_shape_preserving():
    clean = torch.linspace(-1.0, 1.0, 64).reshape(1, 64)
    cfg = CorruptionConfig(probability=1.0, gaussian_std=(0.1, 0.1), impulse_prob=0.05)
    a = inject_external_noise(clean, cfg, torch.Generator().manual_seed(7))
    b = inject_external_noise(clean, cfg, torch.Generator().manual_seed(7))
    assert a.shape == clean.shape
    assert torch.isfinite(a).all()
    assert torch.equal(a, b)
    assert not torch.equal(a, clean)


def test_paired_dataset_preserves_clean_target_and_label():
    source = _tiny_set()
    paired = PairedWindowTensorDataset(
        source,
        corruption=CorruptionConfig(probability=1.0, gaussian_std=(0.2, 0.2)),
        seed=11,
    )
    noisy, clean, label = paired[0]
    assert noisy.shape == clean.shape == (1, 64)
    assert torch.equal(clean, torch.from_numpy(source.x[0]))
    assert label.item() == 1
    assert not torch.equal(noisy, clean)


def test_paired_dataset_refreshes_corruption_between_epochs_or_visits():
    paired = PairedWindowTensorDataset(
        _tiny_set(),
        corruption=CorruptionConfig(probability=1.0, gaussian_std=(0.2, 0.2)),
        seed=11,
    )
    first_noisy, first_clean, _ = paired[0]
    second_noisy, second_clean, _ = paired[0]
    assert torch.equal(first_clean, second_clean)
    assert not torch.equal(first_noisy, second_noisy)


def test_paired_loader_returns_noisy_clean_and_class_batches():
    loader = make_paired_loader(
        _tiny_set(), batch_size=2, shuffle=False,
        corruption={"probability": 1.0, "gaussian_std": [0.1, 0.1]}, seed=3,
    )
    noisy, clean, labels = next(iter(loader))
    assert noisy.shape == clean.shape == (2, 1, 64)
    assert labels.tolist() == [1, 3]


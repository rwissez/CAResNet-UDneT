"""Regression checks for geometry mapping and final calibration invariants."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    import sys
    item = importlib.util.module_from_spec(spec)
    sys.modules[name] = item
    spec.loader.exec_module(item)
    return item


def test_new_gear_relocates_orders_and_invalid_inputs_fail():
    mapping = module("015/physics_mapping.py", "mapping015_test")
    old = mapping.GearSpec(28, 100, 4, 25).orders()
    new = mapping.GearSpec(30, 90, 3, 25).orders()
    assert old == {"carrier": .21875, "planet_pass": 3.125}
    assert new == {"carrier": .25, "planet_pass": 2.25}
    with pytest.raises(ValueError):
        mapping.GearSpec(0, 90, 3, 25).orders()


def test_reference_uses_train_files_only(tmp_path):
    mapping = module("015/physics_mapping.py", "mapping015_reference_test")
    rows = []
    for i in range(5):
        rows.append({"split": "train", "channel": 1, "file": f"a{i}.MAT",
                     **{name: 1. for name in mapping.FEATURES}})
    rows.append({"split": "test", "channel": 1, "file": "held.MAT",
                 **{name: 1e8 for name in mapping.FEATURES}})
    path = tmp_path / "files.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    reference = mapping.fit_reference(path)
    assert reference["n_training_files"] == 5
    assert np.allclose(reference["center"], np.log(2))


def test_temperature_cannot_change_predicted_class():
    calibration = module("016/calibrate.py", "calibration016_test")
    logits = np.array([[2., 1., 0., -1., -2.], [0., 3., 1., -2., -1.],
                       [1., 0., 4., -2., -1.]])
    labels = np.array([0, 1, 2])
    temperature = calibration.fit_temperature(logits, labels)
    assert temperature > 0
    assert np.array_equal(softmax(logits, axis=1).argmax(1),
                          softmax(logits / temperature, axis=1).argmax(1))

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("fusion021", Path(__file__).resolve().parents[1] / "fusion.py")
fusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fusion)


def test_alignment_rejects_hash_mismatch():
    w = pd.DataFrame({"sample_id": ["a"], "window_sha256": ["111"], "y_true": [4]})
    p = pd.DataFrame({"sample_id": ["a"], "window_sha256": ["222"], "y_true": [4]})
    with pytest.raises(ValueError, match="hash"):
        fusion.align(w, p)


def test_invalid_physics_forces_waveform_prediction():
    w = np.array([[.05, .05, .05, .05, .8]])
    p = np.array([[.05, .05, .05, .8, .05]])
    out, alpha = fusion.combine(w, p, np.array([.2]), np.array([False]))
    np.testing.assert_allclose(out, w)
    np.testing.assert_allclose(alpha, [1.0])


def test_file_fix_harm_counts():
    y = np.array([4, 4, 4])
    old = np.array([3, 4, 4])
    new = np.array([4, 3, 4])
    assert fusion.fix_harm(y, old, new) == (1, 1)

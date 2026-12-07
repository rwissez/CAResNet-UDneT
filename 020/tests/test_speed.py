import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("speed020", Path(__file__).resolve().parents[1] / "speed.py")
speed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(speed)


def test_clean_20_hz_reference():
    fs = 1000
    t = np.arange(5 * fs) / fs
    raw = np.sin(2 * np.pi * 20 * t)
    result = speed.estimate_speed(raw, fs, 20)
    assert result["valid"]
    assert abs(result["median_hz"] - 20) < .1


def test_silent_reference_is_invalid():
    result = speed.estimate_speed(np.zeros(5000), 1000, 20)
    assert not result["valid"]

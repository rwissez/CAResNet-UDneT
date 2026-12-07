"""Aligned, validity-aware probability fusion primitives."""
import numpy as np
import pandas as pd


def align(wave: pd.DataFrame, physics: pd.DataFrame) -> pd.DataFrame:
    keys = ["sample_id", "window_sha256", "y_true"]
    for frame in (wave, physics):
        if frame.sample_id.duplicated().any():
            raise ValueError("duplicate sample_id")
    merged = wave.merge(physics, on="sample_id", how="inner", validate="one_to_one", suffixes=("_w", "_p"))
    if len(merged) != len(wave) or len(merged) != len(physics):
        raise ValueError("sample_id mismatch")
    for key in keys[1:]:
        if not (merged[f"{key}_w"] == merged[f"{key}_p"]).all():
            raise ValueError(f"{key} hash/label mismatch")
    return merged


def combine(wave: np.ndarray, physics: np.ndarray, alpha: np.ndarray, valid: np.ndarray):
    if wave.shape != physics.shape or wave.ndim != 2:
        raise ValueError("probability shape mismatch")
    alpha = np.where(valid, np.asarray(alpha).reshape(-1), 1.0)
    if len(alpha) != len(wave):
        raise ValueError("weight shape mismatch")
    return alpha[:, None] * wave + (1 - alpha[:, None]) * physics, alpha


def fix_harm(y, old, new):
    y, old, new = map(np.asarray, (y, old, new))
    return int(((old != y) & (new == y)).sum()), int(((old == y) & (new != y)).sum())


def gate_features(w, p, speed, valid):
    eps = 1e-12
    hw = -(w * np.log(w + eps)).sum(1)
    hp = -(p * np.log(p + eps)).sum(1)
    mw = np.sort(w, axis=1)[:, -1] - np.sort(w, axis=1)[:, -2]
    mp = np.sort(p, axis=1)[:, -1] - np.sort(p, axis=1)[:, -2]
    return np.column_stack([w.max(1), p.max(1), hw, hp, mw, mp,
                            np.abs(w-p).sum(1), (w.argmax(1)!=p.argmax(1)).astype(float),
                            np.asarray(speed)/35.0, np.asarray(valid).astype(float)])

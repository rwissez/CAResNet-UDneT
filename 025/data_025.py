"""Canonical SHA-256-verified 4096-pt window loader for Branch 025."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from windgear.data.windowing import make_windows  # noqa: E402


def _load_021():
    spec = importlib.util.spec_from_file_location("t021", _ROOT / "021" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_or_build_window_cache(
    pipeline: Path = _ROOT / "015" / "b" / "outputs_40" / "pipeline",
    features: Path = _ROOT / "024" / "outputs" / "features_300",
    cache_path: Path = _ROOT / "025" / "outputs" / "window_cache.pt",
) -> dict[str, dict[str, np.ndarray]]:
    """Load exact [N, 1, 4096] SHA-256-verified windows aligned with 024/015 splits.

    Split order preserved 1-to-1 with 021.joined(oof/wave, phys) so row indices match
    physics features and cached 015 probabilities identically.
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t21 = _load_021()
    phys = {s: pd.read_csv(features / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(pipeline / "A" / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    oof = t21.load_oof(pipeline / "oof")

    # Map sample_id -> .MAT path from A/*.csv
    mat_lookup: dict[str, str] = {}
    for s in ("train", "calib", "test", "test_ood"):
        for f, grp in wave[s][["file", "group"]].drop_duplicates().itertuples(index=False, name=None):
            mat_lookup[str(f)] = str(grp)

    frames = {"source_oof": t21.joined(oof, phys["train"])}
    for s in ("calib", "test", "test_ood"):
        frames[s] = t21.joined(wave[s], phys[s])

    # Load all 40 MAT files once into sha256 -> float32[1, 4096] window map
    sha_to_win: dict[str, np.ndarray] = {}
    for fname, mpath_str in sorted(mat_lookup.items()):
        mpath = Path(mpath_str)
        if not mpath.exists():
            # Fallback relative to workspace root
            idx = mpath_str.lower().find("data\\")
            if idx == -1:
                idx = mpath_str.lower().find("data/")
            if idx != -1:
                mpath = _ROOT / mpath_str[idx:]
        if not mpath.exists():
            raise FileNotFoundError(f"Missing .MAT file for {fname}: {mpath}")
        mat = loadmat(str(mpath), variable_names=["Data", "SampleRate"])
        raw = np.asarray(mat["Data"], dtype=np.float32)
        wins = make_windows(raw[:, 0][None, :], 4096, 2048, 300, "per_window_std")
        for w in wins:
            digest = hashlib.sha256(w.tobytes()).hexdigest()
            sha_to_win[digest] = w

    out: dict[str, dict[str, np.ndarray]] = {}
    expected = {"source_oof": 6000, "calib": 1500, "test": 1500, "test_ood": 3000}
    for s, n_exp in expected.items():
        df = frames[s]
        if len(df) != n_exp:
            raise ValueError(f"{s} length {len(df)} != {n_exp}")
        shas = df["window_sha256_w"].tolist()
        x_arr = np.stack([sha_to_win[sh] for sh in shas], axis=0).astype(np.float32)
        out[s] = {
            "x": x_arr,  # [N, 1, 4096]
            "y": df["y_true"].to_numpy(dtype=np.int64),
            "speed": df["speed"].to_numpy(dtype=np.float32),
            "file": df["file"].to_numpy(),
            "sample_id": df["sample_id"].to_numpy(),
            "window_sha256": df["window_sha256_w"].to_numpy(),
        }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_path)
    return out

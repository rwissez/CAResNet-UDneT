"""File-safe folds and stable streams for the staged diagnostic experiment."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline_model import envelope_descriptors


def speed_folds(meta: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    speeds = sorted(meta.speed.unique())
    if len(speeds) < 2:
        raise ValueError("OOF reliability requires at least two training speeds")
    folds = []
    for speed in speeds:
        train = np.flatnonzero(meta.speed.to_numpy() != speed)
        held = np.flatnonzero(meta.speed.to_numpy() == speed)
        if set(meta.iloc[train].file) & set(meta.iloc[held].file):
            raise ValueError("one original file crosses the OOF boundary")
        folds.append((train, held))
    return folds


def identify_windows(dataset) -> pd.DataFrame:
    meta = dataset.meta.reset_index(drop=True).copy()
    ordinal = meta.groupby("file").cumcount()
    meta["sample_id"] = [f"{dataset.split}/{name}/{int(i):04d}"
                         for name, i in zip(meta.file, ordinal)]
    meta["window_sha256"] = [hashlib.sha256(x.tobytes()).hexdigest() for x in dataset.x]
    meta["y_true"] = dataset.y
    if meta.sample_id.duplicated().any():
        raise ValueError("duplicate window identifiers")
    return meta


def audit_splits(datasets: dict) -> None:
    files = {name: set(ds.meta.file) for name, ds in datasets.items()}
    for a in files:
        for b in files:
            if a != b and files[a] & files[b]:
                raise ValueError(f"original file overlap: {a}/{b}")


@torch.no_grad()
def encode(backbone, dataset, device: torch.device, batch_size: int = 32) -> dict:
    backbone.eval()
    feature, descriptor = [], []
    for start in range(0, len(dataset), batch_size):
        stop = min(start + batch_size, len(dataset))
        x = torch.from_numpy(dataset.x[start:stop]).to(device)
        speed = torch.tensor(dataset.meta.iloc[start:stop].speed.to_numpy(), dtype=torch.float32, device=device)
        feature.append(backbone.forward_feature_map(x).float().cpu())
        descriptor.append(envelope_descriptors(x, speed).cpu())
    return {"features": torch.cat(feature), "descriptors": torch.cat(descriptor),
            "labels": torch.as_tensor(dataset.y), "meta": identify_windows(dataset)}


def subset_cache(cache: dict, indices: np.ndarray) -> dict:
    return {key: (value.iloc[indices].reset_index(drop=True) if key == "meta" else value[indices])
            for key, value in cache.items()}


def checkpoint_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

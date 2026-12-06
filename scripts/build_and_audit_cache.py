"""Build the window cache once and audit split isolation / normalization."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.config import load_config  # noqa: E402
from windgear.data.dataset import build_datasets  # noqa: E402

cfg = load_config(ROOT / "configs/wt_5class_ud.json", ["data.layout=presplit"])
ds = build_datasets(cfg, run_quality=False)

out = {}
groups = {}
for split, d in ds.items():
    groups[split] = set(d.meta["group"].astype(str))
    out[split] = {
        "windows": len(d),
        "classes": {str(k): int(v) for k, v in d.class_counts().items()},
        "files": int(d.meta["group"].nunique()),
        "conditions": sorted(d.meta["condition"].astype(str).unique().tolist()),
        "speeds": sorted(int(v) for v in d.meta["speed"].dropna().unique()),
        "x_shape": list(d.x.shape),
        "finite": bool(np.isfinite(d.x).all()),
        "mean_abs": float(np.abs(d.x).mean()),
        "std_mean": float(d.x.std(axis=2).mean()),
        "group_sample": sorted(groups[split])[:2],
    }

overlaps = {}
splits = list(groups)
for i in range(len(splits)):
    for j in range(i + 1, len(splits)):
        a, b = splits[i], splits[j]
        inter = groups[a] & groups[b]
        overlaps[f"{a}-{b}"] = sorted(inter)
out["file_group_overlaps"] = {k: v for k, v in overlaps.items() if v}
out["no_file_crosses_splits"] = not any(overlaps.values())

path = ROOT / "outputs" / "data_split_audit.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
assert out["no_file_crosses_splits"]
assert all(v["finite"] for v in out.values() if isinstance(v, dict) and "finite" in v)

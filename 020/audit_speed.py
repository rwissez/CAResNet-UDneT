"""Audit ch2 as a speed reference on all original WT files, without labels."""
from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("speed020", Path(__file__).with_name("speed.py"))
speed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(speed)


def run(root: Path, output: Path, seconds: int):
    files = sorted(root.glob("*/*/*.MAT"))
    if len(files) != 40:
        raise ValueError(f"expected 40 original files, got {len(files)}")
    rows = []
    for path in files:
        raw = loadmat(path, variable_names=["Data", "SampleRate"])
        fs = int(np.asarray(raw["SampleRate"]).reshape(-1)[0])
        values = np.asarray(raw["Data"])
        if values.ndim != 2 or values.shape[1] < 3:
            raise ValueError(f"no ch2: {path}")
        # Three non-overlapping excerpts expose reference instability cheaply.
        n = min(seconds * fs, len(values) // 3)
        summaries = [speed.estimate_speed(values[start:start+n, 2], fs, float(path.stem.split("_")[-1]))
                     for start in (0, (len(values)-n)//2, len(values)-n)]
        rows.append({"file": path.name, "split": path.parents[1].name,
                     "nominal_hz": float(path.stem.split("_")[-1]),
                     "valid": all(s["valid"] for s in summaries),
                     "median_hz": float(np.nanmedian([s["median_hz"] for s in summaries])),
                     "max_rel_err": float(np.nanmax([s["rel_err"] for s in summaries])),
                     "max_std_rel": float(np.nanmax([s["std_rel"] for s in summaries])),
                     "min_snr_db": float(min(s["snr_db"] for s in summaries))})
        print(rows[-1], flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print(f"valid_files={sum(r['valid'] for r in rows)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "data/wt_split")
    ap.add_argument("--output", type=Path, default=ROOT / "020/outputs/speed_report.csv")
    ap.add_argument("--seconds", type=int, default=8)
    a = ap.parse_args(); run(a.root, a.output, a.seconds)

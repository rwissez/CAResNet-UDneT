"""Read-only raw-record audit for missing-tooth versus wear."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat
from scipy.signal import hilbert
from scipy.stats import kurtosis


def features(path: Path, sample_length: int = 8192, segments: int = 24) -> dict:
    variables = {name: shape for name, shape, _ in whosmat(path)}
    if "Data" not in variables or len(variables["Data"]) != 2:
        raise ValueError(f"unexpected MAT structure: {path}")
    mat = loadmat(path, variable_names=["Data", "SampleRate"])
    data = mat["Data"]
    rate = float(np.asarray(mat["SampleRate"]).reshape(-1)[0])
    if data.shape[1] != 4 or not np.isfinite(data).all():
        raise ValueError(f"invalid four-channel signal: {path}")
    speed = int(path.stem.split("_")[-1])
    offsets = np.linspace(0, data.shape[0] - sample_length, segments, dtype=int)
    excerpts = np.stack([data[i:i + sample_length].T for i in offsets])
    digest = hashlib.sha256(np.ascontiguousarray(excerpts).tobytes()).hexdigest()
    row = {"class": path.parent.parent.name, "condition": int(path.parent.name),
           "speed": speed, "file": path.name, "samples": int(data.shape[0]),
           "sample_rate": rate, "sample_digest": digest}
    for ch in range(4):
        x = excerpts[:, ch].astype(np.float64)
        center = x - x.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(center ** 2, axis=1))
        crest = np.max(np.abs(center), axis=1) / np.maximum(rms, 1e-12)
        # Envelope modulation at the known shaft speed and first three harmonics.
        env = np.abs(hilbert(center, axis=1))
        env -= env.mean(axis=1, keepdims=True)
        spectrum = np.abs(np.fft.rfft(env * np.hanning(sample_length), axis=1))
        freqs = np.fft.rfftfreq(sample_length, 1 / rate)
        band = (freqs >= 5) & (freqs <= 200)
        denom = np.maximum(np.sqrt((spectrum[:, band] ** 2).mean(axis=1)), 1e-12)
        row[f"ch{ch}_rms"] = float(np.median(rms))
        row[f"ch{ch}_crest"] = float(np.median(crest))
        row[f"ch{ch}_kurtosis"] = float(np.median(kurtosis(center, axis=1, fisher=False)))
        for order in (1, 2, 3):
            frequency = speed * order
            peak = spectrum[:, np.abs(freqs - frequency) <= rate / sample_length].max(axis=1)
            row[f"ch{ch}_order{order}"] = float(np.median(peak / denom))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/wt_planetary"))
    parser.add_argument("--out", type=Path, default=Path("006/analysis"))
    parser.add_argument("--all-classes", action="store_true")
    args = parser.parse_args()
    categories = ("healthy", "broken", "missing_tooth", "root_crack", "wear") if args.all_classes else ("missing_tooth", "wear")
    files = sorted(p for category in categories
                   for p in (args.root / category).rglob("*.MAT"))
    expected = 25 if args.all_classes else 10
    if len(files) != expected:
        raise ValueError(f"expected {expected} source files, found {len(files)}")
    rows = []
    for path in files:
        row = features(path)
        rows.append(row)
        print(path.name, "done", flush=True)
    frame = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = "raw_all_classes" if args.all_classes else "raw_missing_wear"
    frame.to_csv(args.out / f"{stem}_features.csv", index=False)
    duplicates = frame[frame.duplicated("sample_digest", keep=False)][["file", "sample_digest"]]
    summary = {"files": len(files), "classes": frame.groupby("class").size().to_dict(),
               "duplicate_sampled_records": duplicates.to_dict("records"),
               "sample_rate_values": sorted(frame.sample_rate.unique().tolist())}
    (args.out / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

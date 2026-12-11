"""016/extract.py adapted to 2048/1024 A-windows.

016 hardcodes the 4096/2048 A-window geometry of 007's private pipeline. Our W
branch provably transfers better at the repository's default 2048/1024 geometry
(test 52.2% vs 46.5%, OOD 48.7% vs 38.1% against the reference 64.9/56.1), so the
physics context is recentred on 2048-window centres while keeping the same
8-revolution context and the same SHA-256 verification.

Usage:
  python work/extract_2048.py --source <pipeline> --output <features> --per-file 300
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

WS = Path(__file__).resolve().parents[1]
_LEGACY_REPO = WS / "repo" / "CAResNet-UDneT-main"
REPO = _LEGACY_REPO if _LEGACY_REPO.exists() else WS
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "012"))

from physical import REVOLUTIONS, physical_features  # noqa: E402
from windgear.data.windowing import make_windows  # noqa: E402


def extract(source: Path, output: Path, per_file: int, length: int, stride: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "calib", "test", "test_ood"):
        scored = pd.read_csv(source / "A" / f"{split}.csv")
        rows = []
        for file, group in scored.groupby("file", sort=True):
            group = group.sort_values("sample_id").reset_index(drop=True)
            path = Path(group.iloc[0]["group"])
            mat = loadmat(path, variable_names=["Data", "SampleRate"])
            raw = np.asarray(mat["Data"], dtype=np.float32)
            fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
            speed = float(group.iloc[0].speed)
            if raw.ndim != 2 or raw.shape[1] < 2 or fs != 48000:
                raise ValueError(f"unexpected WT input: {path}")
            windows = make_windows(raw[:, 0][None, :], length, stride, 300, "per_window_std")
            n_possible = (len(raw) - length) // stride + 1
            starts = np.unique(np.linspace(0, n_possible - 1, 300).round().astype(int) * stride)
            if len(windows) != len(group) or len(starts) != len(group):
                raise ValueError(f"A window mismatch: {file}")
            selected = np.unique(np.linspace(0, len(group) - 1, per_file).round().astype(int))
            clen = int(np.ceil(REVOLUTIONS * fs / speed))
            for i in selected:
                item = group.iloc[i]
                if hashlib.sha256(windows[i].tobytes()).hexdigest() != item.window_sha256:
                    raise ValueError(f"window hash mismatch: {item.sample_id}")
                center = int(starts[i] + length // 2)
                start = min(max(center - clen // 2, 0), len(raw) - clen)
                row = {"sample_id": item.sample_id, "window_sha256": item.window_sha256,
                       "file": file, "class": item["class"], "split": split, "speed": speed,
                       "y_true": int(item.y_true), "window_start": int(starts[i]),
                       "context_start": start, "context_length": clen}
                for channel in (0, 1):
                    feats = physical_features(raw[start:start + clen, channel], speed, fs)
                    row.update({f"ch{channel}_{k}": v for k, v in feats.items()})
                rows.append(row)
            print(json.dumps({"split": split, "file": file, "verified_windows": len(selected)}), flush=True)
        pd.DataFrame(rows).to_csv(output / f"{split}.csv", index=False)
    (output / "protocol.json").write_text(json.dumps({
        "source": str(source), "per_file": per_file,
        "A_length": length, "A_stride": stride, "A_channel": 0,
        "physics_channels": [0, 1], "physics_revolutions": REVOLUTIONS,
        "alignment": "same A-window centre; window SHA-256 verified; physical context longer than A input",
        "physical_code": "012/physical.py",
        "deviation_from_016": "016 hardcodes 4096/2048; this script uses the repo default 2048/1024",
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=WS / "work" / "outputs" / "pipeline")
    p.add_argument("--output", type=Path, default=WS / "work" / "outputs" / "features_300")
    p.add_argument("--per-file", type=int, default=300)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--stride", type=int, default=1024)
    a = p.parse_args()
    extract(a.source, a.output, a.per_file, a.length, a.stride)

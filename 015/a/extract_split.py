"""Extract 015 physical file features from the 40-record split."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "012"))
from physical import REVOLUTIONS, physical_features


def run(root, output, segments=24):
    paths = sorted(root.glob("*/*/*.MAT"))
    if len(paths) != 40:
        raise ValueError(f"expected 40 original files, got {len(paths)}")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        mat = loadmat(path, variable_names=["Data", "SampleRate"])
        data = np.asarray(mat["Data"])
        fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
        speed = float(path.stem.split("_")[-1])
        length = int(np.ceil(REVOLUTIONS * fs / (speed * .99)))
        if data.ndim != 2 or data.shape[1] < 2 or len(data) < length:
            raise ValueError(f"invalid signal {path}")
        starts = np.linspace(0, len(data)-length, segments, dtype=int)
        mapped, sensitivity = [], []
        for start in starts:
            excerpt = data[start:start+length, 1]
            values = [physical_features(excerpt, speed * factor, fs)
                      for factor in (1., .99, 1.01)]
            mapped.append(values[0])
            keys = ("band1_fault_h1", "band2_fault_h1", "band3_fault_h1",
                    "band2_side_h1", "band2_fault_h2", "crest", "kurtosis")
            sensitivity.append(np.sqrt(np.mean([
                max(abs(np.log1p(max(values[i][key], 0)) -
                        np.log1p(max(values[0][key], 0))) for i in (1, 2))**2
                for key in keys])))
        feature = pd.DataFrame(mapped).median(numeric_only=True)
        rows.append({"split": path.parent.parent.name, "file": path.name,
                     "class": path.parent.name, "condition": int(path.stem[1]),
                     "speed": speed, "channel": 1,
                     "mapping_sensitivity_rms": float(np.median(sensitivity)), **feature.to_dict()})
        print(f"{len(rows)}/{len(paths)} {path.name}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "files.csv", index=False)
    (output / "protocol.json").write_text(json.dumps({"source": "data/wt_split",
        "n_original_files": len(paths), "segments_per_file": segments,
        "revolutions": REVOLUTIONS, "channel": 1,
        "speed_perturbation": "nominal ±1%; sensitivity is descriptive"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT/"data/wt_split")
    p.add_argument("--output",type=Path,default=ROOT/"015/a/outputs_40/audit")
    a=p.parse_args()
    run(a.root,a.output)

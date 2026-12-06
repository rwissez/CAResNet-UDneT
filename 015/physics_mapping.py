"""Map a gearbox recording to dimensionless orders; report reference distance."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "012"))
from physical import REVOLUTIONS, physical_features

FEATURES = ("band1_fault_h1", "band2_fault_h1", "band3_fault_h1",
            "band2_side_h1", "band2_fault_h2", "crest", "kurtosis")


@dataclass(frozen=True)
class GearSpec:
    sun_teeth: int
    ring_teeth: int
    planet_count: int
    speed_hz: float
    sample_rate: int = 48000
    channel: int = 1

    def orders(self):
        if min(self.sun_teeth, self.ring_teeth, self.planet_count,
               self.speed_hz, self.sample_rate) <= 0 or self.channel < 0:
            raise ValueError("invalid gear, speed, sampling or channel specification")
        return {"carrier": self.sun_teeth / (self.sun_teeth + self.ring_teeth),
                "planet_pass": self.planet_count * self.ring_teeth /
                               (self.sun_teeth + self.ring_teeth)}


def fit_reference(audit: Path):
    rows = pd.read_csv(audit)
    rows = rows[(rows.split == "train") & (rows.channel == 1)]
    if rows.file.nunique() < 5:
        raise ValueError("at least five independent training files required")
    values = np.log1p(rows[list(FEATURES)].clip(lower=0).to_numpy(dtype=float))
    return {"features": FEATURES, "center": values.mean(0).tolist(),
            "scale": np.maximum(values.std(0), 1e-4).tolist(),
            "n_training_files": int(rows.file.nunique()),
            "scope": "unlabeled train-file feature reference; distance is not a probability"}


def map_recording(path: Path, spec: GearSpec, reference: dict, segments: int = 24,
                  speed_error_fraction: float = .01):
    order = spec.orders()
    if segments < 2 or not 0 < speed_error_fraction < .1:
        raise ValueError("at least two excerpts required")
    mat = loadmat(path, variable_names=["Data", "SampleRate"])
    data = np.asarray(mat["Data"])
    fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
    if fs != spec.sample_rate or data.ndim != 2 or data.shape[1] <= spec.channel:
        raise ValueError("recording and declared sampling/channel do not match")
    length = int(np.ceil(REVOLUTIONS * fs / (spec.speed_hz * (1-speed_error_fraction))))
    if len(data) < length:
        raise ValueError("recording shorter than eight revolutions")
    starts = np.linspace(0, len(data)-length, segments, dtype=int)
    nominal, variation = [], []
    for start in starts:
        excerpt = data[start:start+length, spec.channel]
        mapped = [physical_features(excerpt, spec.speed_hz * factor, fs,
                                    fault_order=order["planet_pass"],
                                    carrier_order=order["carrier"])
                  for factor in (1., 1-speed_error_fraction, 1+speed_error_fraction)]
        nominal.append(mapped[0])
        variation.append({name: max(abs(np.log1p(max(mapped[i][name], 0)) -
                                         np.log1p(max(mapped[0][name], 0))) for i in (1, 2))
                          for name in FEATURES})
    features = pd.DataFrame(nominal).median(numeric_only=True)
    sensitivity = pd.DataFrame(variation).median(numeric_only=True)
    observed = np.log1p(np.maximum(features[list(FEATURES)].to_numpy(dtype=float), 0))
    standardized = (observed - np.asarray(reference["center"])) / np.asarray(reference["scale"])
    return {"file": path.name, "gear": spec.__dict__, "orders": order,
            "features": {k: float(features[k]) for k in FEATURES},
            "speed_error_fraction": speed_error_fraction,
            "feature_speed_sensitivity": {k: float(sensitivity[k]) for k in FEATURES},
            "mapping_sensitivity_rms": float(np.sqrt(np.mean(sensitivity.to_numpy()**2))),
            "reference_distance_rms": float(np.sqrt(np.mean(standardized**2))),
            "max_abs_standardized_feature": float(np.max(np.abs(standardized))),
            "interpretation": "descriptive distribution shift, not calibrated error risk"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument("--spec", type=Path, required=True,
                        help="JSON with sun_teeth, ring_teeth, planet_count, speed_hz, sample_rate, channel")
    parser.add_argument("--audit", type=Path, default=ROOT / "012/outputs/audit/files.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = GearSpec(**json.loads(args.spec.read_text(encoding="utf-8")))
    result = map_recording(args.recording, spec, fit_reference(args.audit))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)

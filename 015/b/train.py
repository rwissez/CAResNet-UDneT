"""015/B: uncertainty gate with train-reference physics-distance attenuation."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gate014", ROOT / "014/train.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
original_attach = base.attach
original_load_physics = base.load_physics


class MismatchGate(base.Gate):
    """Reduce the physical logit intervention as reference distance grows."""
    def __init__(self, phys_dim):
        super().__init__(phys_dim)
        self.log_distance_scale = nn.Parameter(torch.tensor(0.))
        self.log_sensitivity_scale = nn.Parameter(torch.tensor(0.))

    def forward(self, raw, corrected, risk, physical):
        logits, correction_gate, physical_gate, shift = super().forward(raw, corrected, risk, physical)
        distance = physical[:, -2].clamp_min(0)
        sensitivity = physical[:, -1].clamp_min(0)
        attenuation = torch.exp(-F.softplus(self.log_distance_scale) * distance -
                                F.softplus(self.log_sensitivity_scale) * sensitivity)
        adjusted = shift * attenuation
        logits = logits.clone()
        logits[:, 2] += adjusted - shift
        return logits, correction_gate, physical_gate * attenuation, adjusted


reference = {}


def load_physics(path):
    frame = original_load_physics(path)
    raw = pd.read_csv(path)
    if "mapping_sensitivity_rms" in raw:
        extra = raw[raw.channel.eq(1)][["file", "mapping_sensitivity_rms"]]
        frame = frame.merge(extra, on="file", validate="one_to_one")
    else:
        frame["mapping_sensitivity_rms"] = 0.
    return frame


def attach(meta, physics, mean=None, std=None):
    values, mean, std = original_attach(meta, physics, mean, std)
    if not reference:
        names = sorted(meta.file.unique())
        table = physics.set_index("file").loc[names, list(base.PHYS)]
        raw = np.log1p(np.maximum(table.to_numpy(dtype=np.float32), 0))
        prototype = np.clip((raw - mean) / std, -10, 10)
        pattern = torch.from_numpy(prototype)
        pair = torch.cdist(pattern, pattern) / len(base.PHYS) ** .5
        pair.fill_diagonal_(float("inf"))
        distance_limit = max(float(torch.quantile(pair.min(1).values, .95)), 1e-4)
        speed_limit = max(float(physics.set_index("file").loc[names,"mapping_sensitivity_rms"].quantile(.95)), 1e-4)
        reference.update(names=names, values=pattern,
                         distance_limit=distance_limit, sensitivity_limit=speed_limit)
    distances = torch.cdist(values, reference["values"]) / len(base.PHYS) ** .5
    # Exclude the same original file during OOF training. No fault label is used.
    own = np.array(meta.file)[:, None] == np.array(reference["names"])[None, :]
    distances[torch.from_numpy(own)] = float("inf")
    distance = ((distances.min(1, keepdim=True).values - reference["distance_limit"])
                / reference["distance_limit"]).clamp(0,10)
    sensor = physics.set_index("file").loc[meta.file.to_numpy(), "mapping_sensitivity_rms"].to_numpy(dtype=np.float32)
    sensitivity = torch.from_numpy(np.clip(sensor / reference["sensitivity_limit"] - 1, 0, 10))[:,None]
    return torch.cat([values, distance, sensitivity], 1), mean, std


def run(source, audit, output, epochs, seed):
    reference.clear()
    base.Gate = lambda physical_features: MismatchGate(physical_features + 2)
    base.load_physics = load_physics
    base.attach = attach
    base.run(source, audit, output, epochs, seed)
    protocol = output / "protocol.json"
    record = json.loads(protocol.read_text(encoding="utf-8"))
    record.update({"model": "015/B mismatch-attenuated 014 gate",
                   "distance": "excess beyond train 95th percentile leave-one-file-out nearest-pattern distance; no class labels",
                   "sensitivity": "excess beyond train 95th percentile ±1% nominal-speed sensitivity; zero only for legacy audit without feature",
                   "gate": "exp(-softplus(distance_scale)*distance-softplus(sensitivity_scale)*sensitivity) on physical missing-tooth intervention",
                   "comparison": "same 007 OOF, calib, test and OOD as 014; no new independent gear"})
    protocol.write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT / "007/outputs/pipeline_007")
    p.add_argument("--audit", type=Path, default=ROOT / "012/outputs/audit")
    p.add_argument("--output", type=Path, default=ROOT / "015/b/outputs")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    run(a.source, a.audit, a.output, a.epochs, a.seed)

"""015/B: uncertainty gate with train-reference physics-distance attenuation."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gate014", ROOT / "014/train.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
original_attach = base.attach


class MismatchGate(base.Gate):
    """Reduce the physical logit intervention as reference distance grows."""
    def __init__(self, phys_dim):
        super().__init__(phys_dim)
        self.log_distance_scale = nn.Parameter(torch.tensor(0.))

    def forward(self, raw, corrected, risk, physical):
        logits, correction_gate, physical_gate, shift = super().forward(raw, corrected, risk, physical)
        distance = physical[:, -1].clamp_min(0)
        attenuation = torch.exp(-F.softplus(self.log_distance_scale) * distance)
        adjusted = shift * attenuation
        logits = logits.clone()
        logits[:, 2] += adjusted - shift
        return logits, correction_gate, physical_gate * attenuation, adjusted


def attach(meta, physics, mean=None, std=None):
    values, mean, std = original_attach(meta, physics, mean, std)
    # Distance uses only the same seven training-standardized physical inputs.
    distance = values.square().mean(1, keepdim=True).sqrt()
    return torch.cat([values, distance], 1), mean, std


def run(source, audit, output, epochs, seed):
    base.Gate = lambda physical_features: MismatchGate(physical_features + 1)
    base.attach = attach
    base.run(source, audit, output, epochs, seed)
    protocol = output / "protocol.json"
    record = json.loads(protocol.read_text(encoding="utf-8"))
    record.update({"model": "015/B mismatch-attenuated 014 gate",
                   "distance": "RMS of seven train-standardized physical features; no class labels",
                   "gate": "exp(-softplus(trainable_scale)*distance) on physical missing-tooth intervention",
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

"""Fit final-prediction temperature on calib files only and audit frozen splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")


def read_split(path: Path, prefix: str = "logit_"):
    frame = pd.read_csv(path)
    logits = frame[[f"{prefix}{c}" for c in CLASSES]].to_numpy(dtype=np.float64)
    labels = frame.y_true.to_numpy(dtype=int)
    if not np.isfinite(logits).all() or len(frame) != len(labels):
        raise ValueError("invalid decision logits")
    return frame, logits, labels


def fit_temperature(logits, labels):
    def objective(log_temperature):
        z = logits / np.exp(log_temperature)
        return float(-log_softmax(z, axis=1)[np.arange(len(labels)), labels].mean())
    result = minimize_scalar(objective, bounds=(-3, 4), method="bounded")
    if not result.success:
        raise RuntimeError("temperature fit failed")
    return float(np.exp(result.x))


def metrics(logits, labels, temperature, threshold):
    prob = softmax(logits / temperature, axis=1)
    pred = prob.argmax(1)
    conf = prob.max(1)
    correct = pred == labels
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(float((bins == i).mean() * abs(correct[bins == i].mean() - conf[bins == i].mean()))
              for i in range(10) if (bins == i).any())
    accepted = conf >= threshold
    return {"accuracy": float(correct.mean()), "mean_confidence": float(conf.mean()),
            "ece10": ece, "nll": float(-np.log(np.maximum(prob[np.arange(len(labels)), labels], 1e-12)).mean()),
            "brier": float(np.mean(np.sum((prob - np.eye(5)[labels]) ** 2, axis=1))),
            "coverage": float(accepted.mean()),
            "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
            "accepted_errors": int((~correct & accepted).sum())}


def run(gate_dir: Path, external: Path, output: Path):
    if output.exists() and any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    calib, z_calib, y_calib = read_split(gate_dir / "calib.csv")
    temp = fit_temperature(z_calib, y_calib)
    # A fixed descriptive 80% calib coverage; no claimed risk guarantee.
    threshold = float(np.quantile(softmax(z_calib / temp, axis=1).max(1), .2))
    rows = []
    for split in ("calib", "test", "test_ood"):
        frame, logits, labels = read_split(gate_dir / f"{split}.csv")
        for mode, t in (("raw", 1.), ("temperature", temp)):
            rows.append({"split": split, "mode": mode, "n_files": int(frame.file.nunique()),
                         "n_windows": len(frame), **metrics(logits, labels, t, threshold)})
    if external.is_file():
        frame, logits, labels = read_split(external, "gate014_")
        for mode, t in (("raw", 1.), ("temperature", temp)):
            rows.append({"split": "external_c2_25", "mode": mode,
                         "n_files": int(frame.file.nunique()), "n_windows": len(frame),
                         **metrics(logits, labels, t, threshold)})
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    (output / "calibration.json").write_text(json.dumps({
        "temperature": temp, "confidence_threshold": threshold,
        "fit_files": sorted(calib.file.unique().tolist()),
        "fit": "calib NLL only; one shared temperature",
        "threshold": "calib 20th confidence percentile; descriptive 80% coverage, no error guarantee",
        "test_or_external_used_for_selection": False
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-dir", type=Path, default=ROOT / "014/outputs/gate")
    parser.add_argument("--external", type=Path,
                        default=ROOT / "014/outputs/external_c2_25/predictions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "016/outputs/calibration")
    args = parser.parse_args()
    run(args.gate_dir, args.external, args.output)

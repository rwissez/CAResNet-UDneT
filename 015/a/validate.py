"""File-level, train-reference validation of 015 physical mapping."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "015"))
from physics_mapping import FEATURES, fit_reference


def run(audit, output):
    output.mkdir(parents=True, exist_ok=True)
    files = pd.read_csv(audit)
    files = files[files.channel.eq(1)].copy()
    ref = fit_reference(audit)
    values = np.log1p(files[list(FEATURES)].clip(lower=0).to_numpy(float))
    z = (values - np.asarray(ref["center"])) / np.asarray(ref["scale"])
    files["reference_distance"] = np.sqrt(np.mean(z*z, axis=1))
    train = files[files.split.eq("train")]
    # A diagnostic, not a learned classifier: train-only missing-tooth boundary.
    yes = train[train["class"].eq("missing_tooth")].band2_fault_h1
    no = train[~train["class"].eq("missing_tooth")].band2_fault_h1
    boundary = float((yes.min() + no.max()) / 2)
    files["physical_missing_prediction"] = files.band2_fault_h1 >= boundary
    files["physical_missing_correct"] = files.physical_missing_prediction.eq(files["class"].eq("missing_tooth"))
    files.to_csv(output / "file_evidence.csv", index=False)
    summary = files.groupby("split", sort=False).agg(
        original_files=("file", "nunique"),
        missing_boundary_correct=("physical_missing_correct", "sum"),
        median_reference_distance=("reference_distance", "median")).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    (output / "protocol.json").write_text(json.dumps({
        "reference": "train files, channel 1, seven log features", "boundary": boundary,
        "boundary_fit": "train files only", "unit": "original recording",
        "limitation": "one known WT geometry; no independent workpiece validation"
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit", type=Path, default=ROOT / "012/outputs/audit/files.csv")
    p.add_argument("--output", type=Path, default=ROOT / "015/a/outputs")
    a = p.parse_args()
    run(a.audit, a.output)

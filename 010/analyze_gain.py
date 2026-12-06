"""Measure whether error risk predicts correction benefit before training a gate."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def run(baseline, correction, output):
    baseline, correction, output = Path(baseline), Path(correction), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for split in ("train", "calib", "test", "test_ood"):
        a = pd.read_csv(baseline / "A" / f"{split}.csv")
        b = pd.read_csv(correction / f"{split}.csv")
        if set(a.sample_id) != set(b.sample_id) or a.sample_id.duplicated().any() or b.sample_id.duplicated().any():
            raise ValueError("unaligned windows")
        b = b.set_index("sample_id").loc[a.sample_id].reset_index()
        if not (a.window_sha256 == b.window_sha256).all() or not (a.y_true == b.y_true).all():
            raise ValueError("windows or labels changed")
        a_correct, b_correct = a.pred == a.y_true, b.pred == b.y_true
        risk = pd.read_csv(baseline / "C" / f"{split}.csv").set_index("sample_id").loc[a.sample_id]
        benefit = (~a_correct & b_correct).astype(int)
        harm = (a_correct & ~b_correct).astype(int)
        record = {"split": split, "windows": len(a), "benefit": int(benefit.sum()), "harm": int(harm.sum()),
                  "risk_mean_benefit": float(risk.estimated_base_error.to_numpy()[benefit == 1].mean()) if benefit.sum() else None,
                  "risk_mean_harm": float(risk.estimated_base_error.to_numpy()[harm == 1].mean()) if harm.sum() else None,
                  "benefit_risk_auroc": float(roc_auc_score(benefit, risk.estimated_base_error)) if 0 < benefit.sum() < len(a) else None}
        records.append(record)
        pd.DataFrame({"sample_id": a.sample_id, "file": a.file, "true_class": a.true_class,
                      "A_pred": a.pred, "B_pred": b.pred, "base_error_risk": risk.estimated_base_error.to_numpy(),
                      "correction_benefit": benefit, "correction_harm": harm}).to_csv(output / f"{split}_gain.csv", index=False)
    pd.DataFrame(records).to_csv(output / "gain_summary.csv", index=False)
    print(pd.DataFrame(records).to_string(index=False))
    print("Test/OOD analysis is diagnostic only; never fit a gate on these labels.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default=str(ROOT / "007" / "outputs" / "pipeline_007"))
    p.add_argument("--correction", default=str(ROOT / "009" / "outputs" / "aligned"))
    p.add_argument("--output", default=str(ROOT / "010" / "outputs" / "gain_audit"))
    a = p.parse_args()
    run(a.baseline, a.correction, a.output)

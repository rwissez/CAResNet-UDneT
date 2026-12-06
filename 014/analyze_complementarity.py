"""Frozen paired-window audit of CAResNet A and the 011 order branch."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "014/outputs/complementarity"
OUT.mkdir(parents=True, exist_ok=True)
rows = []
details = []
for split in ("calib", "test", "test_ood"):
    a = pd.read_csv(ROOT / f"007/outputs/pipeline_007/A/{split}.csv")
    s = pd.read_csv(ROOT / f"011/outputs/dual_branch/spectral/{split}.csv")
    m = a.merge(s, on="sample_id", suffixes=("_a", "_s"), validate="one_to_one")
    if len(m) != len(a) or not (m.window_sha256_a == m.window_sha256_s).all():
        raise ValueError("the branches do not share exactly the same windows")
    m["a_correct"] = m.pred_a == m.y_true_a
    m["spectral_correct"] = m.pred_s == m.y_true_a
    for cls, part in m.groupby("true_class_a", sort=False):
        rows.append({"split": split, "class": cls, "n": len(part),
                     "a_only": int((part.a_correct & ~part.spectral_correct).sum()),
                     "spectral_only": int((~part.a_correct & part.spectral_correct).sum()),
                     "both_correct": int((part.a_correct & part.spectral_correct).sum()),
                     "both_wrong": int((~part.a_correct & ~part.spectral_correct).sum())})
    wear = m[(m.true_class_a == "wear") & (m.pred_a == 3)]
    for correct, part in wear.groupby("spectral_correct"):
        details.append({"split": split, "subset": "wear predicted crack by A",
                        "spectral_correct": bool(correct), "n": len(part),
                        "a_confidence_mean": float(part.confidence_a.mean()),
                        "a_entropy_mean": float(part.entropy_a.mean()),
                        "spectral_confidence_mean": float(part.confidence_s.mean()),
                        "spectral_entropy_mean": float(part.entropy_s.mean())})
    candidate = m[m.pred_s == 4]
    rows.append({"split": split, "class": "spectral_predicted_wear", "n": len(candidate),
                 "true_wear": int((candidate.y_true_a == 4).sum()),
                 "false_wear": int((candidate.y_true_a != 4).sum())})
pd.DataFrame(rows).to_csv(OUT / "paired_counts.csv", index=False)
pd.DataFrame(details).to_csv(OUT / "wear_crack_subset.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

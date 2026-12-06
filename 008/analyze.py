"""File-level class/domain geometry audit; no test-driven model selection."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "007"))


def run(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    arrays = {}
    for split in ("train", "calib", "test", "test_ood"):
        import torch
        cache = torch.load(source / "feature_cache" / f"{split}.pt", map_location="cpu", weights_only=False)
        frame = pd.read_csv(source / "A" / f"{split}.csv")
        if list(cache["meta"].sample_id) != list(frame.sample_id):
            raise ValueError("feature and prediction window IDs differ")
        features = cache["features"].mean(-1).numpy()
        descriptors = cache["descriptors"].numpy()
        arrays[split] = (frame, features, descriptors)
        for file, group in frame.groupby("file"):
            ids = group.index.to_numpy()
            record = {"split": split, "file": file, "class": group.true_class.iloc[0],
                      "speed": group.speed.iloc[0], "condition": group.condition.iloc[0],
                      "windows": len(ids), "accuracy": float((group.pred == group.y_true).mean()),
                      "margin": float(np.mean(np.sort(group.filter(regex="^p_").to_numpy(), axis=1)[:, -1] -
                                               np.sort(group.filter(regex="^p_").to_numpy(), axis=1)[:, -2]))}
            record.update({f"order_{i+1}": float(descriptors[ids, i].mean()) for i in range(8)})
            rows.append(record)
    files = pd.DataFrame(rows)
    files.to_csv(output / "file_features.csv", index=False)
    train_frame, train_feat, train_desc = arrays["train"]
    # Fit prototypes exclusively to original training files, one vote per file.
    prototypes = {}
    for label in ("missing_tooth", "wear"):
        ids = np.flatnonzero(train_frame.true_class.to_numpy() == label)
        means = [train_feat[np.intersect1d(ids, np.flatnonzero(train_frame.file == f))].mean(0)
                 for f in train_frame.iloc[ids].file.unique()]
        prototypes[label] = np.mean(means, axis=0)
    differences = []
    for split, (frame, features, desc) in arrays.items():
        for file, group in frame.groupby("file"):
            if group.true_class.iloc[0] not in prototypes:
                continue
            vec = features[group.index].mean(0)
            distances = {label: float(np.linalg.norm(vec - center)) for label, center in prototypes.items()}
            differences.append({"split": split, "file": file, "true_class": group.true_class.iloc[0],
                                **{f"distance_{key}": value for key, value in distances.items()},
                                "nearest_class": min(distances, key=distances.get)})
    pd.DataFrame(differences).to_csv(output / "class_geometry.csv", index=False)
    summary = {"note": "exploratory file-level audit; held-out labels used for analysis only",
               "train_files": int((files.split == "train").sum()), "other_files": int((files.split != "train").sum()),
               "target_file_geometry_accuracy": {split: float((group.true_class == group.nearest_class).mean())
                      for split, group in pd.DataFrame(differences).groupby("split")}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(ROOT / "007" / "outputs" / "pipeline_007"))
    p.add_argument("--output", default=str(ROOT / "008" / "outputs" / "audit"))
    a = p.parse_args()
    run(a.source, a.output)

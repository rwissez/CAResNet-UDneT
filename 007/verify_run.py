"""Verify unchanged baseline, file-held-out provenance and replayed predictions."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from inference import DiagnosticPipeline
from windgear.data.dataset import build_datasets
from pipeline_eval import write_json


def verify(output, device):
    from pipeline_evaluate import stable_evaluation
    stable_evaluation()
    output = Path(output).resolve()
    completed = json.loads((output / "completed.json").read_text())
    final = torch.load(output / "final_model.pt", map_location="cpu", weights_only=False)
    original = torch.load(output / "stage_a.pt", map_location="cpu", weights_only=False)
    assert set(final["backbone"]) == set(original["state_dict"])
    for key, value in final["backbone"].items():
        torch.testing.assert_close(value, original["state_dict"][key], rtol=0, atol=0)
    pipeline = DiagnosticPipeline(output / "final_model.pt", device)
    datasets = build_datasets(pipeline.cfg, run_quality=False)
    checked = {}
    for split, ds in datasets.items():
        ids = np.linspace(0, len(ds)-1, min(10, len(ds)), dtype=int)
        result = pipeline(torch.from_numpy(ds.x[ids]).to(device),
                          torch.tensor(ds.meta.iloc[ids].speed.to_numpy(), dtype=torch.float32, device=device))
        for stage in ("A", "B", "C"):
            frame = pd.read_csv(output / stage / f"{split}.csv")
            assert len(frame) == len(ds) and frame.sample_id.is_unique
            np.testing.assert_array_equal(frame.y_true, ds.y)
            cols = [f"logit_{name}" for name in pipeline.cfg["data"]["class_names"]]
            np.testing.assert_allclose(frame.iloc[ids][cols].to_numpy(), result[f"logits_{stage}"].cpu().numpy(), atol=2e-4, rtol=2e-4)
        manifest = json.loads((output / "feature_streams" / split / "manifest.json").read_text())
        assert sum(chunk["stop"]-chunk["start"] for chunk in manifest["chunks"]) == len(ds)
        chunk = manifest["chunks"][0]
        with np.load(output / "feature_streams" / split / chunk["file"]) as stream:
            for stage, features in (("A", stream["raw_A"]), ("B", stream["raw_A"]+stream["correction_delta"]),
                                    ("C", stream["raw_A"]+stream["gate_C"]*stream["correction_delta"])):
                with torch.no_grad():
                    logits = pipeline.backbone.fc(torch.from_numpy(features).to(device).flatten(1)).cpu().numpy()
                np.testing.assert_allclose(logits, stream[f"logits_{stage}"], atol=2e-4, rtol=2e-4)
        checked[split] = {"windows": len(ds), "replayed_windows": len(ids), "full_map_chunks": len(manifest["chunks"])}
    held_files = []
    for manifest in (output / "oof").glob("fold_*/manifest.json"):
        fold = json.loads(manifest.read_text())
        assert not set(fold["train_files"]) & set(fold["held_files"])
        held_files.extend(fold["held_files"])
    assert len(held_files) == len(set(held_files))
    assert set(held_files) == set(datasets["train"].meta.file)
    result = {"passed": True, "smoke": completed["smoke"], "baseline_unchanged": True,
              "oof_files_disjoint_and_exhaustive": True, "splits": checked}
    write_json(output / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    torch.set_num_threads(2)
    verify(args.output, args.device)

"""Replay fixed snapshots and save complete A/B/C feature streams, no training."""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inference import DiagnosticPipeline
from pipeline_data import identify_windows
from pipeline_eval import write_json
from pipeline_model import decision_features
from windgear.data.dataset import build_datasets


def export(output, device):
    output = Path(output).resolve()
    pipeline = DiagnosticPipeline(output / "final_model.pt", device)
    datasets = build_datasets(pipeline.cfg, run_quality=False)
    for split, dataset in datasets.items():
        cache_path = output / "feature_cache" / f"{split}.pt"
        if not cache_path.exists():
            raise FileNotFoundError("Run pipeline_evaluate.py first to save the exact evaluation features")
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        folder = output / "feature_streams" / split
        folder.mkdir(parents=True, exist_ok=True)
        meta = identify_windows(dataset)
        manifest = []
        for start in range(0, len(dataset), 64):
            stop = min(start+64, len(dataset))
            with torch.no_grad():
                raw_tensor = cache["features"][start:stop].to(device)
                descriptor = cache["descriptors"][start:stop].to(device)
                delta_tensor = pipeline.correction(raw_tensor, descriptor)
                a = pipeline.backbone.fc(raw_tensor.flatten(1))
                b = pipeline.backbone.fc((raw_tensor+delta_tensor).flatten(1))
                risk = pipeline.risk(decision_features(a, b, raw_tensor, delta_tensor)).sigmoid()
                gate_tensor = pipeline.gate(raw_tensor, delta_tensor, risk)
                c = pipeline.backbone.fc((raw_tensor+gate_tensor*delta_tensor).flatten(1))
            raw, delta, gate = [v.cpu().numpy() for v in (raw_tensor, delta_tensor, gate_tensor)]
            name = f"{start:06d}_{stop:06d}.npz"
            # Lossless float32 factors reconstruct every full stage map.
            np.savez_compressed(folder / name, sample_id=meta.sample_id.iloc[start:stop].to_numpy(dtype=str),
                                raw_A=raw, correction_delta=delta, gate_C=gate,
                                logits_A=a.cpu().numpy(), logits_B=b.cpu().numpy(), logits_C=c.cpu().numpy())
            manifest.append({"file": name, "start": start, "stop": stop})
        write_json(folder / "manifest.json", {"formula": {"A": "raw_A", "B": "raw_A+correction_delta",
                    "C": "raw_A+gate_C*correction_delta"}, "dtype": "float32", "chunks": manifest})
        print(f"Complete feature streams saved: {split}, {len(dataset)} windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(HERE.parent)
    torch.set_num_threads(2)
    from pipeline_evaluate import stable_evaluation
    stable_evaluation()
    export(args.output, args.device)

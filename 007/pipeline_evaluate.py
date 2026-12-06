"""Re-evaluate fixed snapshots with consistent float32 arithmetic; no training."""
import argparse
import os
from pathlib import Path
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from inference import DiagnosticPipeline
from windgear.data.dataset import build_datasets
from windgear.uncertainty.evaluator import fit_calibration, evaluate_split
from pipeline_data import encode
from pipeline_eval import predict, export_stream, metrics, paired_transitions, write_json


def stable_evaluation():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def evaluate_saved(output, device):
    output = Path(output).resolve()
    stable_evaluation()
    pipeline = DiagnosticPipeline(output / "final_model.pt", device)
    model, branch, risk, gate = pipeline.backbone, pipeline.correction, pipeline.risk, pipeline.gate
    cfg = pipeline.cfg
    names = cfg["data"]["class_names"]
    datasets = build_datasets(cfg, run_quality=False)
    caches = {name: encode(model, ds, device) for name, ds in datasets.items()}
    (output / "feature_cache").mkdir(exist_ok=True)
    for name, cache in caches.items():
        torch.save(cache, output / "feature_cache" / f"{name}.pt")
    summary, frames = [], {}
    for stage in ("A", "B", "C"):
        predictions = {name: predict(cache, model.fc, branch, risk, gate, device, stage) for name, cache in caches.items()}
        context = fit_calibration(predictions["calib"]["logits"], caches["calib"]["labels"].numpy(), cfg)
        write_json(output / stage / "calibration.json", context)
        for name, cache in caches.items():
            frame = export_stream(output / stage / f"{name}.csv", cache, predictions[name], names, context["temperature"])
            frames[stage, name] = frame
            result = metrics(frame, names)
            uncertainty = evaluate_split(predictions[name]["logits"], cache["labels"].numpy(), cfg, context)
            result["uncertainty"] = {k: uncertainty[k] for k in ("V0", "V2", "selective")}
            write_json(output / stage / f"{name}_metrics.json", result)
            summary.append({"stage": stage, "split": name, "accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
                            "file_accuracy": result["file_accuracy"], "ece": uncertainty["V2"]["ece"],
                            "aurc": uncertainty["V2"]["aurc"], **{f"recall_{k}": v for k, v in result["recall"].items()}})
    pd.DataFrame(summary).to_csv(output / "comparison.csv", index=False)
    transitions = []
    for name in caches:
        for a, b in (("A", "B"), ("B", "C"), ("A", "C")):
            for label in ["all"] + names:
                left, right = frames[a, name], frames[b, name]
                if label != "all":
                    left, right = left[left.true_class == label], right[right.true_class == label]
                transitions.append({"split": name, "from": a, "to": b, "class": label, **paired_transitions(left, right)})
    pd.DataFrame(transitions).to_csv(output / "transitions.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    table = pd.DataFrame(summary)
    for name in ("calib", "test", "test_ood"):
        rows = table[table.split == name]
        ax.plot(rows.stage, rows.macro_f1, "o-", label=name)
    ax.set_ylabel("Macro-F1")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    from report import build_report
    from export_features import export
    build_report(output)
    export(output, str(device))
    write_json(output / "evaluation_runtime.json", {"precision": "float32", "cudnn_benchmark": False, "tf32": False, "trained_or_selected_models": False})
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    evaluate_saved(args.output, torch.device(args.device))

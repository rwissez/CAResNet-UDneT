"""Frozen evaluation of condition-2 25 Hz recordings; no fitting or selection."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "007"), str(ROOT / "011"), str(ROOT / "012"), str(ROOT)]
from inference import DiagnosticPipeline
from physical import physical_features, REVOLUTIONS
from fuse import fuse
from windgear.data.mat_io import load_signal
from windgear.data.windowing import make_windows

NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
dual_spec = importlib.util.spec_from_file_location("dual011_train", ROOT / "011/train.py")
dual_module = importlib.util.module_from_spec(dual_spec)
dual_spec.loader.exec_module(dual_module)
OrderBranch, order_spectrum = dual_module.OrderBranch, dual_module.order_spectrum


def recording(path: Path, cls: str, pipeline, spectral, fusion, gate, gate_state,
              selection, device: torch.device, segments: int = 24):
    speed = float(path.stem.split("_")[-1])
    fs = pipeline.cfg["data"]["sample_rate"]
    raw = load_signal(path)
    if raw.shape[0] < 2:
        raise ValueError(f"two vibration channels required: {path}")
    length = int(np.ceil(REVOLUTIONS * fs / speed))
    starts = np.linspace(0, raw.shape[1] - length, segments, dtype=int)
    physical = pd.DataFrame([physical_features(raw[1, start:start+length], speed, fs)
                             for start in starts]).median(numeric_only=True)
    win = make_windows(raw[[0]], 4096, 2048, 300, normalize="per_window_std")
    del raw
    rows = []
    with torch.no_grad():
        for offset in range(0, len(win), 32):
            x = torch.from_numpy(win[offset:offset+32]).to(device)
            speeds = torch.full((len(x),), speed, device=device)
            pred = pipeline(x, speeds)
            orders = order_spectrum(x, speeds)
            spec, fused = spectral(orders, pred["logits_A"])
            _, fused011 = fusion(orders, pred["logits_A"])
            for i in range(len(x)):
                row = {"file": path.name, "class": cls, "condition": 2,
                       "speed": speed, "sample_id": f"external/{path.name}/{offset+i:04d}",
                       "y_true": NAMES.index(cls),
                       "residual_ratio": float(pred["correction"][i].square().mean().sqrt() /
                                               pred["raw_features"][i].square().mean().sqrt().clamp_min(1e-6))}
                for name, values in (("A", pred["logits_A"]), ("B", pred["logits_B"]),
                                     ("spectral", spec), ("fusion011", fused011)):
                    for j, label in enumerate(NAMES):
                        row[f"{name}_{label}"] = float(values[i, j])
                rows.append(row)
    frame = pd.DataFrame(rows)
    a = frame[["file", "class", "condition", "speed", "sample_id", "y_true"]].copy()
    a["pred"] = frame[[f"A_{n}" for n in NAMES]].to_numpy().argmax(1)
    for n in NAMES:
        a[f"logit_{n}"] = frame[f"A_{n}"]
    evidence = pd.DataFrame([{"file": path.name, "band2_fault_h1": physical.band2_fault_h1}])
    physical_fused = fuse(a, evidence, selection["threshold"], selection["scale"],
                          selection["selected"]["weight"])
    for n in NAMES:
        frame[f"fixed012_{n}"] = physical_fused[f"logit_{n}"]
    # 014 uses the same 20-dimensional decision vector as its training script.
    base = torch.tensor(frame[[f"A_{n}" for n in NAMES]].to_numpy(), dtype=torch.float32)
    corrected = torch.tensor(frame[[f"B_{n}" for n in NAMES]].to_numpy(), dtype=torch.float32)
    p, q = base.softmax(1), corrected.softmax(1)
    entropy = lambda z: -(z * z.clamp_min(1e-8).log()).sum(1, keepdim=True)
    margin = lambda z: z.topk(2, dim=1).values[:, :1] - z.topk(2, dim=1).values[:, 1:]
    risk = torch.cat([p, q, (p-q).abs(), entropy(p), entropy(q), margin(p), margin(q),
                      torch.tensor(frame.residual_ratio.to_numpy(), dtype=torch.float32)[:, None].clamp(max=10)], 1)
    phys = np.log1p(np.maximum(np.array([physical[k] for k in gate_state["physics_features"]], dtype=np.float32), 0))
    phys = np.clip((phys-gate_state["physics_mean"])/gate_state["physics_std"], -10, 10)
    with torch.no_grad():
        z, cg, pg, shift = gate(base, corrected, risk,
                                 torch.tensor(np.broadcast_to(phys, (len(frame), len(phys))).copy()))
    for j, n in enumerate(NAMES):
        frame[f"gate014_{n}"] = z[:, j].numpy()
    frame["correction_gate"] = cg.numpy()
    frame["physical_gate"] = pg.numpy()
    frame["physical_missing_shift"] = shift.numpy()
    frame["band2_fault_h1"] = physical.band2_fault_h1
    print(f"evaluated {path.name}: {len(frame)} windows", flush=True)
    return frame


def summarize(frame: pd.DataFrame):
    y = frame.y_true.to_numpy()
    rows = []
    base = frame[[f"A_{n}" for n in NAMES]].to_numpy().argmax(1)
    for name in ("A", "B", "spectral", "fusion011", "fixed012", "gate014"):
        logits = frame[[f"{name}_{n}" for n in NAMES]].to_numpy()
        prob = softmax(logits, axis=1)
        pred = prob.argmax(1)
        conf = prob.max(1)
        bins = np.minimum((conf*10).astype(int), 9)
        ece = sum((bins==i).mean()*abs((pred[bins==i]==y[bins==i]).mean()-conf[bins==i].mean())
                  for i in range(10) if (bins==i).any())
        cm = confusion_matrix(y, pred, labels=range(5))
        for file, group in frame.groupby("file", sort=True):
            ids = group.index.to_numpy()
            old, new = base[ids] == y[ids], pred[ids] == y[ids]
            rows.append({"model": name, "scope": file, "n": len(ids),
                         "accuracy": float(new.mean()), "macro_f1": None,
                         "confidence": float(conf[ids].mean()), "ece10_raw": None,
                         "wrong_to_right": int((~old&new).sum()),
                         "right_to_wrong": int((old&~new).sum()),
                         "true_class": group["class"].iloc[0],
                         "predicted_file": NAMES[prob[ids].mean(0).argmax()]})
        old, new = base == y, pred == y
        rows.append({"model": name, "scope": "all", "n": len(y),
                     "accuracy": float(accuracy_score(y,pred)),
                     "macro_f1": float(f1_score(y,pred,labels=range(5),average="macro",zero_division=0)),
                     "confidence": float(conf.mean()), "ece10_raw": float(ece),
                     "wrong_to_right": int((~old&new).sum()),
                     "right_to_wrong": int((old&~new).sum()),
                     "missing_recall": float(cm[2,2]/max(cm[2].sum(),1)),
                     "wear_recall": float(cm[4,4]/max(cm[4].sum(),1)),
                     "confusion": json.dumps(cm.tolist())})
    return pd.DataFrame(rows)


def main(root: Path, output: Path, device: str, self_check: bool = False):
    if output.exists() and any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(device)
    source = ROOT / "007/outputs/pipeline_007"
    pipeline = DiagnosticPipeline(source / "final_model.pt", device)
    spectral = OrderBranch().to(device).eval()
    fusion = OrderBranch().to(device).eval()
    dual = ROOT / "011/outputs/dual_branch"
    spectral.load_state_dict(torch.load(dual / "spectral_best.pt", map_location=device, weights_only=False)["state_dict"])
    fusion.load_state_dict(torch.load(dual / "fusion_best.pt", map_location=device, weights_only=False)["state_dict"])
    gate_spec = importlib.util.spec_from_file_location("gate014_train", ROOT / "014/train.py")
    gate_module = importlib.util.module_from_spec(gate_spec)
    gate_spec.loader.exec_module(gate_module)
    Gate = gate_module.Gate
    state = torch.load(ROOT / "014/outputs/gate/best.pt", map_location="cpu", weights_only=False)
    gate = Gate(len(state["physics_features"])).eval()
    gate.load_state_dict(state["state_dict"])
    selection = json.loads((ROOT / "012/outputs/physical_gate/selection.json").read_text())
    if self_check:
        path = root / "wear/2/W2_20.MAT"
        frame = recording(path, "wear", pipeline, spectral, fusion, gate, state, selection, device)
        references = (("A", source / "A/test_ood.csv"),
                      ("B", source / "B/test_ood.csv"),
                      ("spectral", dual / "spectral/test_ood.csv"),
                      ("fusion011", dual / "fusion/test_ood.csv"),
                      ("gate014", ROOT / "014/outputs/gate/test_ood.csv"))
        for name, reference in references:
            ref = pd.read_csv(reference).query("file == 'W2_20.MAT'").reset_index(drop=True)
            delta = np.max(np.abs(frame[[f"{name}_{n}" for n in NAMES]].to_numpy() -
                                  ref[[f"logit_{n}" for n in NAMES]].to_numpy()))
            print(f"self-check {name} max absolute logit difference: {delta:.6g}", flush=True)
            if delta > 1e-3:
                raise ValueError(f"frozen {name} inference does not reproduce saved predictions")
        return
    files = [root / c / "2" / f"{prefix}2_25.MAT" for c, prefix in
             zip(NAMES, ("N", "B", "M", "R", "W"))]
    if any(not p.is_file() for p in files):
        raise FileNotFoundError("all five condition-2 25 Hz records are required")
    frames = [recording(path, cls, pipeline, spectral, fusion, gate, state, selection, device)
              for path, cls in zip(files, NAMES)]
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(output / "predictions.csv", index=False)
    summary = summarize(frame)
    summary.to_csv(output / "comparison.csv", index=False)
    (output / "protocol.json").write_text(json.dumps({
        "source_files": [str(p.relative_to(root)) for p in files],
        "frozen": ["007", "011", "012", "014"],
        "window": "4096 points, 2048 stride, 300 spaced windows per file",
        "physics": "24 eight-revolution excerpts per file; ch1 median",
        "selection_on_external_labels": False,
        "confidence": "raw softmax; ECE10 is descriptive and not recalibrated"
    }, indent=2), encoding="utf-8")
    print(summary[summary.scope.eq("all")].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "data/wt_planetary")
    parser.add_argument("--output", type=Path, default=ROOT / "014/outputs/external_c2_25")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--self-check", action="store_true")
    a = parser.parse_args()
    main(a.root, a.output, a.device, a.self_check)

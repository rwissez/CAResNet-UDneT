"""Evaluate class-conditional W/P routing on aligned 021 windows.

No target labels are used to fit the route.  The route is selected from
source-OOF class specialization and the physical meaning of each branch:

* P is a physics/order branch specialised in tooth faults (broken, missing,
  wear); it is used when it predicts one of those classes.
* W is the only branch that can recognise healthy / root_crack on target
  speeds; it is used otherwise.

The purpose of this script is to test whether decision-level class routing
is a better level of combination than the scalar confidence gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
FAULT3 = (1, 2, 4)          # broken, missing_tooth, wear
SPLITS = ("source_oof", "calib", "test", "test_ood")


def route(w: np.ndarray, p: np.ndarray, allowed) -> np.ndarray:
    """Use P only when it predicts an allowed class; otherwise keep W."""
    w, p = np.asarray(w), np.asarray(p)
    if w.shape != p.shape:
        raise ValueError("W/P shape mismatch")
    return np.where(np.isin(p, tuple(allowed)), p, w)


def file_predictions(pred: np.ndarray, files: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Majority vote per original file; return (file_names, predictions)."""
    pred, files = np.asarray(pred), np.asarray(files)
    names = pd.unique(files)
    out = []
    for name in names:
        values, counts = np.unique(pred[files == name], return_counts=True)
        out.append(int(values[counts.argmax()]))
    return names, np.asarray(out)


def evaluate(frame: pd.DataFrame, pred: np.ndarray, name: str) -> dict:
    y = frame.y_true.to_numpy()
    base = frame.pred_W.to_numpy()
    files = frame.file.to_numpy()
    names, fpred = file_predictions(pred, files)
    ftrue = np.asarray([int(y[files == name][0]) for name in names])
    wear = pred[y == 4] == 4
    cm = np.zeros((5, 5), dtype=int)
    for t, q in zip(y, pred):
        cm[int(t), int(q)] += 1
    return {
        "split": frame.split.iloc[0] if "split" in frame else "",
        "route": name,
        "n_windows": int(len(y)),
        "n_files": int(len(names)),
        "window_accuracy": float((pred == y).mean()),
        "file_accuracy": float((fpred == ftrue).mean()),
        "file_correct": f"{int((fpred == ftrue).sum())}/{len(names)}",
        "wear_recall": float(wear.mean()) if wear.size else float("nan"),
        "fix_vs_W": int(((base != y) & (pred == y)).sum()),
        "harm_vs_W": int(((base == y) & (pred != y)).sum()),
        "confusion": json.dumps(cm.tolist()),
    }


def rank_routes(frame: pd.DataFrame) -> list[str]:
    """Routes used for the comparison; P_fault3 is the pre-specified primary."""
    return ["W_only", "P_only", "confidence_gate", "P_wear", "P_wear_missing", "P_fault3"]


def apply_route(frame: pd.DataFrame, name: str) -> np.ndarray:
    w = frame.pred_W.to_numpy()
    p = frame.pred_P.to_numpy()
    if name == "W_only":
        return w
    if name == "P_only":
        return p
    if name == "confidence_gate":
        if "pred_risk_gate" not in frame:
            raise ValueError("pred_risk_gate missing")
        return frame.pred_risk_gate.to_numpy()
    if name == "P_wear":
        return route(w, p, (4,))
    if name == "P_wear_missing":
        return route(w, p, (2, 4))
    if name == "P_fault3":
        return route(w, p, FAULT3)
    raise ValueError(f"unknown route: {name}")


def load(source: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for split in SPLITS:
        path = source / f"{split}_windows.csv"
        frame = pd.read_csv(path)
        frame["split"] = split
        frames[split] = frame
    return frames


def run(source: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    frames = load(source)
    rows, per_file = [], []
    for split, frame in frames.items():
        for name in rank_routes(frame):
            pred = apply_route(frame, name)
            rows.append(evaluate(frame, pred, name))
            if name == "P_fault3":
                names, fpred = file_predictions(pred, frame.file.to_numpy())
                y = frame.y_true.to_numpy()
                for file_name, guess in zip(names, fpred):
                    mask = frame.file.to_numpy() == file_name
                    truth = int(y[mask][0])
                    per_file.append({
                        "split": split,
                        "file": file_name,
                        "class": NAMES[truth],
                        "pred_P_fault3": NAMES[int(guess)],
                        "correct": int(guess == truth),
                        "n_windows": int(mask.sum()),
                    })
    comparison = pd.DataFrame(rows).drop(columns="confusion")
    comparison.to_csv(output / "routing_comparison.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "routing_comparison_with_confusion.csv", index=False)
    pd.DataFrame(per_file).to_csv(output / "routing_per_file.csv", index=False)
    (output / "protocol.json").write_text(json.dumps({
        "route": "P_fault3: P if pred_P in {broken, missing_tooth, wear}, else W",
        "selection_basis": "source OOF class specialization + physical mechanism",
        "target_labels_used_for_selection": False,
        "source_windows": 480,
        "target_windows": 120,
        "ood_windows": 240,
        "windows_per_file": 24,
        "caveat": "target records previously inspected; exploratory, not independent confirmation",
    }, indent=2), encoding="utf-8")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=ROOT / "021/outputs/nominal_speed_v3")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "021/outputs/routing_v1")
    args = parser.parse_args()
    run(args.source, args.output)

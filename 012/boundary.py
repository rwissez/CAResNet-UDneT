"""Train-file-only physical missing-tooth screen, with abstention for five-class use."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def evaluate(audit_dir: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    files = pd.read_csv(audit_dir / "files.csv")
    windows = pd.read_csv(audit_dir / "windows.csv")
    feature = "band2_fault_h1"
    channel = 1
    train = files[(files.split == "train") & (files.channel == channel)]
    positive = train[train["class"] == "missing_tooth"][feature]
    negative = train[train["class"] != "missing_tooth"][feature]
    if len(positive) != 2 or len(negative) != 8:
        raise ValueError("unexpected training files")
    gap = float(positive.min() - negative.max())
    if gap <= 0:
        raise ValueError("training files do not support a separating threshold")
    threshold = float((positive.min() + negative.max()) / 2)
    selected = files[files.channel == channel].copy()
    selected["screen_missing"] = selected[feature] > threshold
    selected["correct"] = selected.screen_missing == selected["class"].eq("missing_tooth")
    selected.to_csv(output / "file_screen.csv", index=False)
    chunk = windows[windows.channel == channel].copy()
    chunk["screen_missing"] = chunk[feature] > threshold
    chunk["correct"] = chunk.screen_missing == chunk["class"].eq("missing_tooth")
    chunk.to_csv(output / "window_screen.csv", index=False)
    report = {"channel":channel,"feature":feature,"threshold":threshold,"training_gap":gap,
              "decision":"missing_tooth versus all other classes; negative is not a wear prediction",
              "source":"training file medians only; no held-out threshold tuning",
              "file_results":{split:{"correct":int(g.correct.sum()),"total":len(g)} for split,g in selected.groupby("split")},
              "window_results":{split:{"correct":int(g.correct.sum()),"total":len(g)} for split,g in chunk.groupby("split")}}
    (output / "summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit",type=Path,default=Path(__file__).resolve().parent/"outputs"/"audit")
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"outputs"/"boundary")
    a=p.parse_args()
    evaluate(a.audit,a.output)

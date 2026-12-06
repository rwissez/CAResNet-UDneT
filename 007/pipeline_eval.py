"""Comparable per-window streams and paired, harm-aware evaluations."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score

from pipeline_model import decision_features


def write_json(path, value):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    Path(path).write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def paired_transitions(a, b):
    if a.sample_id.duplicated().any() or b.sample_id.duplicated().any() or set(a.sample_id) != set(b.sample_id):
        raise ValueError("comparison requires the same unique sample IDs")
    joined = a.set_index("sample_id").join(b.set_index("sample_id"), lsuffix="_a", rsuffix="_b")
    if not (joined.y_true_a == joined.y_true_b).all():
        raise ValueError("labels changed between stages")
    ca, cb = joined.pred_a == joined.y_true_a, joined.pred_b == joined.y_true_b
    return {"wrong_to_right": int((~ca & cb).sum()), "right_to_wrong": int((ca & ~cb).sum()),
            "both_right": int((ca & cb).sum()), "both_wrong": int((~ca & ~cb).sum())}


@torch.no_grad()
def predict(cache, head, branch, risk, gate, device, stage, batch_size=64):
    for module in (head, branch, risk, gate):
        if module is not None:
            module.eval()
    collected = {k: [] for k in ("logits", "pooled", "gate_mean", "gate_std", "risk", "residual_ratio")}
    for start in range(0, len(cache["labels"]), batch_size):
        f = cache["features"][start:start+batch_size].to(device)
        d = cache["descriptors"][start:start+batch_size].to(device)
        raw = head(f.flatten(1))
        delta = torch.zeros_like(f) if stage == "A" else branch(f, d)
        u = torch.full((len(f),), float("nan"), device=device)
        g = torch.zeros_like(f) if stage == "A" else torch.ones_like(f)
        if stage == "C":
            u = risk(decision_features(raw, head((f+delta).flatten(1)), f, delta)).sigmoid()
            g = gate(f, delta, u)
        effective = g * delta
        z = f + effective
        vals = [head(z.flatten(1)), z.mean(-1), g.mean((1, 2)), g.std((1, 2)), u,
                effective.square().mean((1, 2)).sqrt() / f.square().mean((1, 2)).sqrt().clamp_min(1e-6)]
        for key, val in zip(collected, vals):
            collected[key].append(val.cpu().numpy())
    return {k: np.concatenate(v) for k, v in collected.items()}


def export_stream(path, cache, prediction, class_names, temperature=1.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logits = prediction["logits"]
    probs = torch.from_numpy(logits / temperature).softmax(1).numpy()
    frame = cache["meta"].copy()
    frame["pred"] = probs.argmax(1)
    frame["confidence"] = probs.max(1)
    frame["entropy"] = -(probs * np.log(np.maximum(probs, 1e-12))).sum(1)
    frame["estimated_base_error"] = prediction["risk"]
    for key in ("gate_mean", "gate_std", "residual_ratio"):
        frame[key] = prediction[key]
    for i, name in enumerate(class_names):
        frame[f"logit_{name}"] = logits[:, i]
        frame[f"p_{name}"] = probs[:, i]
    frame["true_class"] = [class_names[i] for i in frame.y_true]
    frame["predicted_class"] = [class_names[i] for i in frame.pred]
    frame.to_csv(path, index=False)
    np.savez_compressed(path.with_suffix(".npz"), sample_id=frame.sample_id.to_numpy(dtype=str),
                        feature_pooled=prediction["pooled"], descriptors=cache["descriptors"].numpy(),
                        logits=logits, probs=probs, labels=cache["labels"].numpy())
    return frame


def metrics(frame, class_names):
    y, p = frame.y_true.to_numpy(), frame.pred.to_numpy()
    errors = y != p
    cm = confusion_matrix(y, p, labels=range(len(class_names)))
    rows = []
    for name, group in frame.groupby("file"):
        pred = int(group[[f"p_{c}" for c in class_names]].mean().to_numpy().argmax())
        rows.append({"file": name, "y_true": int(group.y_true.iloc[0]), "pred": pred,
                     "correct": pred == int(group.y_true.iloc[0]), "windows": len(group)})
    out = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, labels=range(len(class_names)), average="macro", zero_division=0),
           "confusion": cm, "recall": {c: float(cm[i, i] / max(1, cm[i].sum())) for i, c in enumerate(class_names)},
           "file_accuracy": float(np.mean([r["correct"] for r in rows])), "files": rows}
    if frame.estimated_base_error.notna().all() and len(set(errors)) == 2:
        out["risk_auroc_final_error"] = roc_auc_score(errors, frame.estimated_base_error)
    return out

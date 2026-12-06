"""Train a file-context physics and uncertainty gate on 007 out-of-fold streams."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
PHYS = ("band1_fault_h1", "band2_fault_h1", "band3_fault_h1",
        "band2_side_h1", "band2_fault_h2", "crest", "kurtosis")


def geometry(sun: int, ring: int, planets: int) -> dict:
    if min(sun, ring, planets) <= 0:
        raise ValueError("positive tooth counts and planet count required")
    carrier = sun / (sun + ring)
    return {"sun_teeth": sun, "ring_teeth": ring, "planet_count": planets,
            "carrier_order": carrier, "planet_pass_order": planets * ring / (sun + ring)}


class Gate(nn.Module):
    def __init__(self, phys_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20 + phys_dim, 24), nn.Tanh(),
                                 nn.Linear(24, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 0)

    def forward(self, base, corrected, risk_inputs, physical):
        raw = self.net(torch.cat([risk_inputs, physical], dim=1))
        correction_gate = raw[:, 0].sigmoid()
        evidence_gate = raw[:, 1].sigmoid()
        missing_shift = 6 * torch.tanh(raw[:, 2]) * evidence_gate
        fused = base + correction_gate[:, None] * (corrected - base)
        fused = fused.clone()
        fused[:, 2] += missing_shift
        return fused, correction_gate, evidence_gate, missing_shift


def load_physics(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame.channel.eq(1)].copy()
    if frame.file.duplicated().any() or not set(PHYS).issubset(frame.columns):
        raise ValueError("missing or duplicate physical file features")
    return frame[["file", *PHYS]]


def attach(meta: pd.DataFrame, physics: pd.DataFrame, mean=None, std=None):
    joined = meta[["file"]].merge(physics, on="file", how="left", validate="many_to_one")
    if len(joined) != len(meta) or joined[list(PHYS)].isna().any().any():
        raise ValueError("physical evidence missing for some original files")
    raw = np.log1p(np.maximum(joined[list(PHYS)].to_numpy(dtype=np.float32), 0))
    if mean is None:
        mean, std = raw.mean(0), np.maximum(raw.std(0), 1e-4)
    return torch.from_numpy(np.clip((raw - mean) / std, -10, 10)), mean, std


def load_oof(source: Path):
    parts = [torch.load(p, map_location="cpu", weights_only=False)
             for p in sorted((source / "oof").glob("fold_*/held_stream.pt"))]
    if not parts:
        raise FileNotFoundError("007 out-of-fold streams required")
    meta = pd.concat([p["meta"] for p in parts], ignore_index=True)
    if meta.sample_id.duplicated().any():
        raise ValueError("duplicate out-of-fold sample IDs")
    return {key: torch.cat([p[key] for p in parts]) for key in
            ("base_logits", "corrected_logits", "risk_inputs", "labels")}, meta


def load_split(source: Path, split: str):
    a = pd.read_csv(source / "A" / f"{split}.csv")
    b = pd.read_csv(source / "B" / f"{split}.csv")
    if list(a.sample_id) != list(b.sample_id) or a.sample_id.duplicated().any():
        raise ValueError("A/B windows are not paired")
    names = [f"logit_{c}" for c in CLASSES]
    base = torch.tensor(a[names].to_numpy(), dtype=torch.float32)
    corrected = torch.tensor(b[names].to_numpy(), dtype=torch.float32)
    p, q = base.softmax(1), corrected.softmax(1)
    entropy = lambda z: -(z * z.clamp_min(1e-8).log()).sum(1, keepdim=True)
    margin = lambda z: (z.topk(2, dim=1).values[:, :1] - z.topk(2, dim=1).values[:, 1:])
    # The 007 risk vector contains a fifth scalar, relative feature correction.
    # It is exported as residual_ratio in the B prediction stream.
    relative = torch.tensor(b.residual_ratio.to_numpy(), dtype=torch.float32)[:, None]
    risk = torch.cat([p, q, (p-q).abs(), entropy(p), entropy(q),
                      margin(p), margin(q), relative.clamp(max=10)], dim=1)
    return {"base_logits": base, "corrected_logits": corrected,
            "risk_inputs": risk, "labels": torch.tensor(a.y_true.to_numpy(), dtype=torch.long)}, a


@torch.no_grad()
def predict(model, arrays, phys):
    model.eval()
    return model(arrays["base_logits"], arrays["corrected_logits"],
                 arrays["risk_inputs"], phys)


def report(split, model, arrays, meta, phys, output):
    logits, cgate, pgate, shift = predict(model, arrays, phys)
    y = arrays["labels"].numpy()
    base = arrays["base_logits"].argmax(1).numpy()
    new = logits.argmax(1).numpy()
    probs = logits.softmax(1).numpy()
    out = meta[["file", "class", "condition", "speed", "sample_id"]].copy()
    out["y_true"], out["pred_base"], out["pred"] = y, base, new
    out["confidence"] = probs.max(1)
    out["entropy"] = -(probs * np.log(np.maximum(probs, 1e-12))).sum(1)
    out["correction_gate"] = cgate.numpy()
    out["physical_gate"] = pgate.numpy()
    out["physical_missing_shift"] = shift.numpy()
    for i, name in enumerate(CLASSES):
        out[f"logit_{name}"] = logits[:, i].numpy()
    out.to_csv(output / f"{split}.csv", index=False)
    good_old, good_new = base == y, new == y
    cm = confusion_matrix(y, new, labels=range(5))
    return {"split": split, "n_windows": len(y), "n_files": int(out.file.nunique()),
            "accuracy": float(accuracy_score(y, new)),
            "macro_f1": float(f1_score(y, new, labels=range(5), average="macro", zero_division=0)),
            "base_accuracy": float(good_old.mean()),
            "wrong_to_right": int((~good_old & good_new).sum()),
            "right_to_wrong": int((good_old & ~good_new).sum()),
            "missing_recall": float(cm[2, 2] / max(cm[2].sum(), 1)),
            "wear_recall": float(cm[4, 4] / max(cm[4].sum(), 1)),
            "confusion": json.dumps(cm.tolist())}


def run(source: Path, audit: Path, output: Path, epochs: int, seed: int):
    if output.exists() and any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    physics = load_physics(audit / "files.csv")
    train, train_meta = load_oof(source)
    train_phys, mean, std = attach(train_meta, physics)
    splits = {"oof": (train, train_meta, train_phys)}
    for split in ("calib", "test", "test_ood"):
        arrays, meta = load_split(source, split)
        p, _, _ = attach(meta, physics, mean, std)
        splits[split] = (arrays, meta, p)
    if set(train_meta.file) & set(splits["calib"][1].file):
        raise ValueError("calibration file leakage")
    model = Gate(len(PHYS))
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    best = (-1., 0)
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        for ids in torch.randperm(len(train["labels"])).split(64):
            z, cg, pg, shift = model(train["base_logits"][ids],
                                     train["corrected_logits"][ids],
                                     train["risk_inputs"][ids], train_phys[ids])
            loss = F.cross_entropy(z, train["labels"][ids]) + 0.002 * shift.square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        ca, _, cp = splits["calib"]
        z, _, _, _ = predict(model, ca, cp)
        score = float(f1_score(ca["labels"], z.argmax(1), labels=range(5),
                               average="macro", zero_division=0))
        row = {"epoch": epoch, "oof_loss": float(np.mean(losses)), "calib_macro_f1": score}
        history.append(row)
        print(json.dumps(row), flush=True)
        if score > best[0] + 1e-8:
            best = (score, epoch)
            torch.save({"state_dict": model.state_dict(), "physics_features": PHYS,
                        "physics_mean": mean, "physics_std": std,
                        "geometry": geometry(28, 100, 4), "epoch": epoch,
                        "calib_macro_f1": score}, output / "best.pt")
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    model.load_state_dict(torch.load(output / "best.pt", weights_only=False)["state_dict"])
    rows = [report(split, model, *parts, output) for split, parts in splits.items()]
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    (output / "protocol.json").write_text(json.dumps({
        "fit": "007 speed-held-out OOF streams only", "epoch_selection": "calib original files",
        "physics": "012 channel 1 file-median context; no label threshold",
        "physical_geometry": geometry(28, 100, 4),
        "test_used_for_training_or_selection": False,
        "caveat": "physics summarizes whole recording; no per-window physical alignment; one gear geometry"
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).drop(columns="confusion").to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "007/outputs/pipeline_007")
    parser.add_argument("--audit", type=Path, default=ROOT / "012/outputs/audit")
    parser.add_argument("--output", type=Path, default=ROOT / "014/outputs/gate")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.source, args.audit, args.output, args.epochs, args.seed)

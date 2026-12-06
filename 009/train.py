"""Train residual correction with class-conditional cross-speed alignment."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "007"), str(ROOT)]
from pipeline_model import CorrectionBranch
from pipeline_eval import predict, export_stream, metrics, paired_transitions, write_json
from inference import DiagnosticPipeline
from windgear.config import set_seed


def alignment(z, labels, speeds):
    """Class-centroid alignment across the two training speeds, equal class weight."""
    pooled = z.mean(-1)
    losses = []
    for label in labels.unique():
        groups = [pooled[(labels == label) & (speeds == speed)] for speed in speeds.unique()]
        if len(groups) == 2 and min(map(len, groups)) > 0:
            losses.append((groups[0].mean(0)-groups[1].mean(0)).square().mean())
    return torch.stack(losses).mean() if losses else pooled.sum()*0


def run(source, output, device, epochs, weight):
    source, output, device = Path(source), Path(output), torch.device(device)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh output directory")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    set_seed(0, deterministic=True)
    base = DiagnosticPipeline(source / "final_model.pt", device)
    head = base.backbone.fc
    head.requires_grad_(False)
    caches = {s: torch.load(source / "feature_cache" / f"{s}.pt", map_location="cpu", weights_only=False)
              for s in ("train", "calib", "test", "test_ood")}
    branch = CorrectionBranch().to(device)
    branch.fit_normalization(caches["train"]["descriptors"].to(device))
    optim = torch.optim.AdamW(branch.parameters(), lr=1e-4, weight_decay=1e-4)
    def evaluate(cache):
        return predict(cache, head, branch, None, None, device, "B")
    best, best_epoch, patience, rows = -1., 0, 0, []
    train, calib = caches["train"], caches["calib"]
    speeds = torch.tensor(train["meta"].speed.to_numpy(), device=device)
    for epoch in range(1, epochs+1):
        branch.train()
        losses = []
        # Stratify by class and speed so every batch exposes the cross-speed signal.
        groups = {(int(y), int(s)): torch.where((train["labels"] == y) & (speeds.cpu() == s))[0]
                  for y in range(5) for s in sorted(set(speeds.cpu().tolist()))}
        steps = max(1, len(train["labels"]) // 50)
        for _ in range(steps):
            ids = torch.cat([v[torch.randint(len(v), (5,))] for v in groups.values() if len(v)])
            raw, desc, labels = [train[k][ids].to(device) for k in ("features", "descriptors", "labels")]
            sp = speeds[ids]
            delta = branch(raw, desc)
            z = raw + delta
            logits = head(z.flatten(1))
            base_logits = head(raw.flatten(1)).detach()
            ce = F.cross_entropy(logits, labels, reduction="none")
            harm = (F.relu(ce-F.cross_entropy(base_logits, labels, reduction="none")) *
                    base_logits.argmax(1).eq(labels)).mean()
            loss = ce.mean() + 0.5*harm + weight*alignment(z, labels, sp) + 0.01*(delta.square().mean()/raw.square().mean().clamp_min(1e-6))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        val = evaluate(calib)["logits"].argmax(1)
        score = float(f1_score(calib["labels"], val, average="macro"))
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "calib_macro_f1": score}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if score > best + 1e-8:
            best, best_epoch, patience = score, epoch, 0
            torch.save({"branch": branch.state_dict(), "base": base.backbone.state_dict(),
                        "cfg": base.cfg, "source": str(source), "align_weight": weight}, output / "best.pt")
        else:
            patience += 1
        if patience >= 6:
            break
    pd.DataFrame(rows).to_csv(output / "history.csv", index=False)
    branch.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=False)["branch"])
    summary = []
    for split, cache in caches.items():
        frame = export_stream(output / f"{split}.csv", cache, evaluate(cache), base.cfg["data"]["class_names"])
        baseline = pd.read_csv(source / "A" / f"{split}.csv")
        result = metrics(frame, base.cfg["data"]["class_names"])
        row = {"split": split, "macro_f1": result["macro_f1"], "accuracy": result["accuracy"],
               **paired_transitions(baseline, frame)}
        summary.append(row)
    pd.DataFrame(summary).to_csv(output / "comparison.csv", index=False)
    write_json(output / "selection.json", {"best_epoch": best_epoch, "calib_macro_f1": best,
               "alignment_weight": weight, "test_used_for_selection": False})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(ROOT / "007" / "outputs" / "pipeline_007"))
    p.add_argument("--output", default=str(ROOT / "009" / "outputs" / "aligned"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--alignment-weight", type=float, default=0.1)
    a = p.parse_args()
    run(a.source, a.output, a.device, a.epochs, a.alignment_weight)

"""Exploratory 40-file, same-window physics reliability experiment.

No condition-2 test label enters fitting.  Physics uses nominal speed until 020
passes its independent speed-quality gate; this run is therefore not G2/G3 proof.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fusion021", Path(__file__).with_name("fusion.py"))
fusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fusion)
NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
PCOLS = [f"ch{ch}_{key}" for ch in (0, 1)
         for key in ("rms", "crest", "kurtosis") + tuple(
             item for band in (1, 2, 3) for item in
             (f"band{band}_envelope_rms",) + tuple(
                 f"band{band}_{kind}_h{h}" for kind in ("fault", "side") for h in (1, 2, 3, 4)))]


def physics_x(frame):
    x = frame[PCOLS].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("invalid physics features")
    return np.log1p(x)


def fit_p(frame):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, max_iter=2000, class_weight="balanced", random_state=0)).fit(
        physics_x(frame), frame.y_true.to_numpy())


def w_prob(frame):
    logits = frame[[f"logit_{n}" for n in NAMES]].to_numpy(dtype=float)
    return softmax(logits)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    v = np.exp(z)
    return v / v.sum(axis=1, keepdims=True)


def temperature(prob, y):
    logits = np.log(np.clip(prob, 1e-12, 1))
    loss = lambda log_t: -np.log(np.clip(softmax(logits / np.exp(log_t))[np.arange(len(y)), y], 1e-12, 1)).mean()
    return float(np.exp(minimize_scalar(loss, bounds=(np.log(.5), np.log(10)), method="bounded").x))


def calibrate(prob, temp):
    return softmax(np.log(np.clip(prob, 1e-12, 1)) / temp)


def load_oof(path):
    parts = []
    for f in sorted(path.glob("fold_*/held_stream.pt")):
        item = torch.load(f, map_location="cpu", weights_only=False)
        frame = item["meta"].copy().reset_index(drop=True)
        for i, name in enumerate(NAMES):
            frame[f"logit_{name}"] = item["base_logits"][:, i].numpy()
        parts.append(frame)
    if len(parts) != 4:
        raise ValueError("expected four source-speed OOF folds")
    return pd.concat(parts, ignore_index=True)


def joined(wave, physical):
    # Physics was extracted on 24 of 300 verified waveform centers per file.
    wave = wave[wave.sample_id.isin(physical.sample_id)].copy()
    both = fusion.align(wave, physical)
    cols = [f"{c}_p" if c in wave.columns else c for c in PCOLS]
    for src, dst in zip(cols, PCOLS):
        both[dst] = both[src]
    both["y_true"] = both.y_true_w.astype(int)
    both["speed"] = both.speed_w.astype(float)
    both["file"] = both.file_w
    return both


def predict_correctness(model, x):
    return model.predict_proba(x)[:, list(model.classes_).index(1)]


def ece(prob, y, bins=10):
    confidence = prob.max(1)
    correct = prob.argmax(1) == y
    edges = np.linspace(0, 1, bins+1)
    value = 0.0
    for i in range(bins):
        mask = (confidence >= edges[i]) & (confidence < edges[i+1] if i < bins-1 else confidence <= 1)
        if np.any(mask):
            value += np.mean(mask) * abs(np.mean(correct[mask]) - np.mean(confidence[mask]))
    return float(value)


def evaluate(split, frame, w, p, weight, output):
    y = frame.y_true.to_numpy(dtype=int)
    valid = np.ones(len(frame), dtype=bool)  # nominal speed; 020 quality not yet established
    candidates = {"W": (w, np.ones(len(w))), "P": (p, np.zeros(len(w))),
                  "average": fusion.combine(w, p, np.full(len(w), .5), valid),
                  "max_prob": fusion.combine(w, p, w.max(1)/(w.max(1)+p.max(1)), valid),
                  "risk_gate": fusion.combine(w, p, weight, valid)}
    rows, files = [], []
    base = w.argmax(1)
    for name, (prob, alpha) in candidates.items():
        pred = prob.argmax(1)
        fix, harm = fusion.fix_harm(y, base, pred)
        file_ids = frame.groupby("file", sort=True).indices
        file_correct = [int(prob[ids].mean(0).argmax()) == int(y[ids[0]]) for ids in file_ids.values()]
        rows.append({"split": split, "model": name, "n_windows": len(y),
                     "n_files": frame.file.nunique(), "accuracy": float(np.mean(pred == y)),
                     "file_accuracy": float(np.mean(file_correct)), "ece": ece(prob, y),
                     "wear_recall": float(np.mean(pred[y == 4] == 4)) if np.any(y == 4) else np.nan,
                     "fix_vs_W": fix, "harm_vs_W": harm, "alpha_std": float(np.std(alpha))})
        for file, ids in frame.groupby("file", sort=True).indices.items():
            ids = np.asarray(ids)
            ffix, fharm = fusion.fix_harm(y[ids], base[ids], pred[ids])
            files.append({"split": split, "model": name, "file": file, "class": frame.iloc[ids[0]]["class_w"],
                          "n": len(ids), "correct": int(np.sum(pred[ids] == y[ids])),
                          "file_pred": NAMES[int(prob[ids].mean(0).argmax())], "fix": ffix, "harm": fharm})
    detail = frame[["sample_id", "file", "speed", "y_true"]].copy()
    detail["pred_W"] = base
    detail["pred_P"] = p.argmax(1)
    detail["pred_risk_gate"] = candidates["risk_gate"][0].argmax(1)
    detail["alpha_W"] = candidates["risk_gate"][1]
    detail["confidence"] = candidates["risk_gate"][0].max(1)
    detail.to_csv(output / f"{split}_windows.csv", index=False)
    return rows, files


def run(args):
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    physical = {s: pd.read_csv(args.features / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(args.source / "A" / f"{s}.csv") for s in ("calib", "test", "test_ood")}
    source = joined(load_oof(args.source / "oof"), physical["train"])
    if source.file.nunique() != 20 or len(source) != 480:
        raise ValueError("source OOF / physics coverage mismatch")
    # P predicts each held-out speed using only the other three source speeds.
    p_oof = np.zeros((len(source), 5))
    for speed in sorted(source.speed.unique()):
        held = source.speed.to_numpy() == speed
        model = fit_p(source.loc[~held])
        p_oof[held] = model.predict_proba(physics_x(source.loc[held]))
    full_p = fit_p(source)
    calib = joined(wave["calib"], physical["calib"])
    tw = temperature(w_prob(calib), calib.y_true.to_numpy())
    tp = temperature(full_p.predict_proba(physics_x(calib)), calib.y_true.to_numpy())
    w_oof = calibrate(w_prob(source), tw)
    p_oof = calibrate(p_oof, tp)
    # Reliability targets are correctness of *unseen-file* branch predictions.
    x = fusion.gate_features(w_oof, p_oof, source.speed.to_numpy(), np.ones(len(source), bool))
    good_w = (w_oof.argmax(1) == source.y_true.to_numpy()).astype(int)
    good_p = (p_oof.argmax(1) == source.y_true.to_numpy()).astype(int)
    risk_w = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight="balanced", random_state=0)).fit(x, good_w)
    risk_p = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight="balanced", random_state=0)).fit(x, good_p)
    def gate(w, p, speed):
        features = fusion.gate_features(w, p, speed, np.ones(len(w), bool))
        rw, rp = predict_correctness(risk_w, features), predict_correctness(risk_p, features)
        return rw / np.maximum(rw + rp, 1e-9)
    a_oof = gate(w_oof, p_oof, source.speed.to_numpy())
    oof_prob, _ = fusion.combine(w_oof, p_oof, a_oof, np.ones(len(source), bool))
    oof_fix, oof_harm = fusion.fix_harm(source.y_true, w_oof.argmax(1), oof_prob.argmax(1))
    rows, files = evaluate("source_oof", source, w_oof, p_oof, a_oof, out)
    for split in ("calib", "test", "test_ood"):
        frame = joined(wave[split], physical[split])
        w = calibrate(w_prob(frame), tw)
        p = calibrate(full_p.predict_proba(physics_x(frame)), tp)
        rr, ff = evaluate(split, frame, w, p, gate(w, p, frame.speed.to_numpy()), out)
        rows.extend(rr); files.extend(ff)
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(files).to_csv(out / "per_file.csv", index=False)
    joblib.dump({"physics": full_p, "risk_w": risk_w, "risk_p": risk_p, "temperature_w": tw,
                 "temperature_p": tp, "feature_columns": PCOLS}, out / "model.joblib")
    comparison = pd.DataFrame(rows)
    w_ood = comparison.query("split == 'test_ood' and model == 'W'").iloc[0]
    p_ood = comparison.query("split == 'test_ood' and model == 'P'").iloc[0]
    gate_ood = comparison.query("split == 'test_ood' and model == 'risk_gate'").iloc[0]
    gate_test = comparison.query("split == 'test' and model == 'risk_gate'").iloc[0]
    w_test = comparison.query("split == 'test' and model == 'W'").iloc[0]
    passed = bool(p_ood.accuracy >= .5 and gate_ood.accuracy-w_ood.accuracy >= .03 and
                  gate_ood.wear_recall >= .3 and gate_test.accuracy-w_test.accuracy >= -.02 and
                  gate_ood.alpha_std > .05)
    protocol = {"status": "exploratory_nominal_speed", "source_oof": "four held-out source speeds, W and P aligned by sample_id and window SHA256",
                "physics_training": "source only", "risk_training": "source OOF only", "temperature": "condition-2 20 Hz calib only",
                "test_labels_fit": False, "target_adaptation": False,
                "speed_quality_gate": "020 ch2 file audit passed 40/40; not yet coupled to per-window physical feature extraction",
                "source_oof_fix": oof_fix, "source_oof_harm": oof_harm, "temperature_w": tw, "temperature_p": tp,
                "fusion_gate_passed": passed, "recommended_fallback": "W only; show P as review evidence" if not passed else "risk_gate",
                "warning": "test/OOD files inspected previously; results exploratory, not independent confirmation"}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(json.dumps(protocol, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=ROOT / "015/b/outputs_40/pipeline")
    ap.add_argument("--features", type=Path, default=ROOT / "016/outputs/features")
    ap.add_argument("--output", type=Path, default=ROOT / "021/outputs/nominal_speed_v1")
    run(ap.parse_args())

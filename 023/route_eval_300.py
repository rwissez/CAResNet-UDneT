"""P3: 300-window route confirmation (023 E2).

Reuses 021/train.py's fitting, calibration, gate and evaluation functions
verbatim (imported as a module) and changes only the protocol constant that
was hard-coded there: 021 required exactly 480 source windows (24 per file).

Usage:
  python work/run_021_300.py --pipeline <work/outputs/pipeline> \
      --features <work/outputs/features_300> --output <work/outputs/021_300>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[1]
_LEGACY_REPO = WS / "repo" / "CAResNet-UDneT-main"
REPO = _LEGACY_REPO if _LEGACY_REPO.exists() else WS
sys.path.insert(0, str(REPO))

WPP = 300  # windows per file in the 300-window protocol


def load_021():
    spec = importlib.util.spec_from_file_location("t021", REPO / "021" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default=str(WS / "work" / "outputs" / "pipeline"))
    ap.add_argument("--features", default=str(WS / "work" / "outputs" / "features_300"))
    ap.add_argument("--output", default=str(WS / "work" / "outputs" / "021_300"))
    args = ap.parse_args()

    t21 = load_021()
    fusion = t21.fusion
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"use a fresh output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    pipe = Path(args.pipeline) / "A"
    feat = Path(args.features)
    physical = {s: pd.read_csv(feat / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(pipe / f"{s}.csv") for s in ("calib", "test", "test_ood")}
    oof_frame = pd.read_csv(Path(args.pipeline) / "A" / "train_oof.csv")

    source = t21.joined(oof_frame, physical["train"])
    n_files = int(source.file.nunique())
    expected = WPP * n_files
    if n_files != 20 or len(source) != expected:
        raise ValueError(f"source OOF / physics coverage mismatch: {len(source)} != {expected}")

    p_oof = np.zeros((len(source), 5))
    for speed in sorted(source.speed.unique()):
        held = source.speed.to_numpy() == speed
        model = t21.fit_p(source.loc[~held])
        p_oof[held] = model.predict_proba(t21.physics_x(source.loc[held]))
    full_p = t21.fit_p(source)

    calib = t21.joined(wave["calib"], physical["calib"])
    tw = t21.temperature(t21.w_prob(calib), calib.y_true.to_numpy())
    tp = t21.temperature(full_p.predict_proba(t21.physics_x(calib)), calib.y_true.to_numpy())

    w_oof = t21.calibrate(t21.w_prob(source), tw)
    p_oof = t21.calibrate(p_oof, tp)

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = fusion.gate_features(w_oof, p_oof, source.speed.to_numpy(), np.ones(len(source), bool))
    good_w = (w_oof.argmax(1) == source.y_true.to_numpy()).astype(int)
    good_p = (p_oof.argmax(1) == source.y_true.to_numpy()).astype(int)
    risk_w = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight="balanced", random_state=0)).fit(x, good_w)
    risk_p = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight="balanced", random_state=0)).fit(x, good_p)

    def gate(w, p, speed):
        features = fusion.gate_features(w, p, speed, np.ones(len(w), bool))
        rw, rp = t21.predict_correctness(risk_w, features), t21.predict_correctness(risk_p, features)
        return rw / np.maximum(rw + rp, 1e-9)

    a_oof = gate(w_oof, p_oof, source.speed.to_numpy())
    oof_prob, _ = fusion.combine(w_oof, p_oof, a_oof, np.ones(len(source), bool))
    oof_fix, oof_harm = fusion.fix_harm(source.y_true, w_oof.argmax(1), oof_prob.argmax(1))

    rows, files = t21.evaluate("source_oof", source, w_oof, p_oof, a_oof, out)
    probs = {"source_oof": (w_oof, p_oof, source)}
    for split in ("calib", "test", "test_ood"):
        frame = t21.joined(wave[split], physical[split])
        w = t21.calibrate(t21.w_prob(frame), tw)
        p = t21.calibrate(full_p.predict_proba(t21.physics_x(frame)), tp)
        probs[split] = (w, p, frame)
        rr, ff = t21.evaluate(split, frame, w, p, gate(w, p, frame.speed.to_numpy()), out)
        rows.extend(rr)
        files.extend(ff)

    # 022 needs the full class-probability vectors, which 021/evaluate only reduces to argmax.
    for split, (w, p, frame) in probs.items():
        np.savez_compressed(
            out / f"{split}_probs.npz",
            w_prob=w.astype(np.float32),
            p_prob=p.astype(np.float32),
            y_true=frame.y_true.to_numpy(dtype=int),
            files=frame.file.to_numpy().astype("U64"),
            speed=frame.speed.to_numpy(dtype=float),
            sample_id=frame.sample_id.to_numpy().astype("U64"),
        )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(files).to_csv(out / "per_file.csv", index=False)

    protocol = {
        "status": "exploratory_nominal_speed",
        "windows_per_file": WPP,
        "derivation": "021/train.py functions reused verbatim; only the 480-window coverage check parameterised to 300/file",
        "source_oof": "four held-out source speeds, W and P aligned by sample_id and window SHA256",
        "physics_training": "source only",
        "risk_training": "source OOF only",
        "temperature": "condition-2 20 Hz calib only",
        "test_labels_fit": False,
        "target_adaptation": False,
        "source_oof_fix": oof_fix,
        "source_oof_harm": oof_harm,
        "temperature_w": tw,
        "temperature_p": tp,
        "warning": "test/OOD files inspected previously; results exploratory, not independent confirmation",
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

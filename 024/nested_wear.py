"""File/speed nested out-of-fold wear-versus-broken audit.

Input CSV: file,speed,y_true,p_pred,sample_id,window_sha256 and 60 ch*_ features.
All rows are source-domain OOF predictions; target labels never enter fitting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def feature_columns(frame: pd.DataFrame) -> list[str]:
    cols = [c for c in frame if c.startswith(("ch0_", "ch1_"))]
    if len(cols) != 60:
        raise ValueError(f"expected 60 physics features, got {len(cols)}")
    return sorted(cols)


def validate(frame: pd.DataFrame, extra_required: tuple[str, ...] = ()) -> list[str]:
    required = {"file", "speed", "y_true", "p_pred", "sample_id", "window_sha256"} | set(extra_required)
    missing = required - set(frame)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if frame.sample_id.duplicated().any():
        raise ValueError("duplicate sample_id")
    if (frame.groupby("file").speed.nunique() != 1).any():
        raise ValueError("a file spans multiple speeds")
    if (frame.groupby("file").y_true.nunique() != 1).any():
        raise ValueError("a file spans multiple classes")
    if frame.speed.nunique() < 3:
        raise ValueError("nested speed holdout requires at least three speeds")
    cols = feature_columns(frame)
    if not np.isfinite(frame[cols].to_numpy(dtype=float)).all():
        raise ValueError("non-finite physics features")
    return cols


def model_fit(frame: pd.DataFrame, cols: list[str]):
    subset = frame[frame.y_true.isin([1, 4])]
    if subset.y_true.nunique() != 2:
        raise ValueError("training fold needs broken and wear")
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=2000, random_state=0
    )).fit(np.log1p(np.maximum(subset[cols].to_numpy(dtype=float), 0)),
           (subset.y_true.to_numpy() == 4).astype(int))


def predict(model, frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    x = np.log1p(np.maximum(frame[cols].to_numpy(dtype=float), 0))
    return model.predict_proba(x)[:, 1]


def choose_threshold(scores: np.ndarray, y: np.ndarray, eligible: np.ndarray) -> float | None:
    """Choose the highest-recall threshold with >=95% wear precision.

    All eligible true classes count toward false positives; a classifier
    trained on wear/broken must not silently ignore healthy or crack harm.
    """
    candidates = np.unique(np.r_[scores[eligible], 1.0])
    valid = []
    for tau in candidates:
        override = eligible & (scores >= tau)
        tp = int((override & (y == 4)).sum())
        fp = int((override & (y != 4)).sum())
        if tp and tp / (tp + fp) >= .95:
            valid.append((tp, -fp, float(tau)))
    return max(valid)[2] if valid else None


def nested_oof(frame: pd.DataFrame, gate_col: str = "p_pred", base_col: str = "p_pred") -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = validate(frame, extra_required=(gate_col, base_col))
    speeds = sorted(frame.speed.unique())
    rows, thresholds = [], []
    for held in speeds:
        train = frame[frame.speed != held]
        test = frame[frame.speed == held].copy()
        inner_score = np.full(len(train), np.nan)
        for inner in sorted(train.speed.unique()):
            fit = train[train.speed != inner]
            val = train[train.speed == inner]
            inner_score[train.speed.to_numpy() == inner] = predict(model_fit(fit, cols), val, cols)
        if not np.isfinite(inner_score).all():
            raise ValueError("incomplete inner OOF")
        tau = choose_threshold(inner_score, train.y_true.to_numpy(), train[gate_col].to_numpy() == 1)
        model = model_fit(train, cols)
        test["wear_score"] = predict(model, test, cols)
        test["held_speed"] = held
        test["threshold"] = tau
        test["override"] = (test[gate_col] == 1) & (test.wear_score >= tau) if tau is not None else False
        test["pred_after"] = np.where(test.override, 4, test[base_col])
        rows.append(test)
        thresholds.append({"held_speed": float(held), "threshold": tau,
                           "train_files": int(train.file.nunique()),
                           "test_files": int(test.file.nunique()),
                           "eligible_inner": int((train[gate_col] == 1).sum())})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(thresholds)


def apply_override(
    base_pred: np.ndarray,
    gate_pred: np.ndarray,
    wear_score: np.ndarray,
    tau: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply frozen wear-vs-broken override safely (no-op when tau is None)."""
    base = np.asarray(base_pred, dtype=int)
    gate = np.asarray(gate_pred, dtype=int)
    score = np.asarray(wear_score, dtype=float)
    if tau is None or not np.isfinite(tau):
        return base.copy(), np.zeros(len(base), dtype=bool)
    override = (gate == 1) & (score >= float(tau))
    return np.where(override, 4, base), override


def fit_deploy_wear_model(
    frame: pd.DataFrame,
    gate_col: str = "p_pred",
    base_col: str = "p_pred",
) -> tuple[object, list[str], float | None, pd.DataFrame, pd.DataFrame]:
    """Run nested speed-OOF, freeze deployment tau on OOF scores, and fit full source model."""
    scored_oof, folds_df = nested_oof(frame, gate_col=gate_col, base_col=base_col)
    cols = feature_columns(frame)
    tau_deploy = choose_threshold(
        scored_oof["wear_score"].to_numpy(),
        scored_oof["y_true"].to_numpy(),
        scored_oof[gate_col].to_numpy() == 1,
    )
    full_model = model_fit(frame, cols)
    return full_model, cols, tau_deploy, scored_oof, folds_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("output directory must be fresh")
    frame = pd.read_csv(args.source)
    scored, thresholds = nested_oof(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.out / "oof_scores.csv", index=False)
    thresholds.to_csv(args.out / "thresholds.csv", index=False)
    y = scored.y_true.to_numpy()
    before = scored.p_pred.to_numpy()
    after = scored.pred_after.to_numpy()
    report = {"files": int(scored.file.nunique()), "windows": int(len(scored)),
              "fix": int(((before != y) & (after == y)).sum()),
              "harm": int(((before == y) & (after != y)).sum()),
              "broken_harm": int(((y == 1) & (before == 1) & (after != 1)).sum()),
              "wear_recall_before": float((before[y == 4] == 4).mean()),
              "wear_recall_after": float((after[y == 4] == 4).mean())}
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

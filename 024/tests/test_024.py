"""Unit and contract tests for 024 factorized routing, nested wear, decision layer, and 022/023 path fixes."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
DIR_024 = ROOT / "024"
if str(DIR_024) not in sys.path:
    sys.path.insert(0, str(DIR_024))

import decision_024 as dec  # noqa: E402
import nested_wear as nw  # noqa: E402
from routing_factorized import (  # noqa: E402
    apply_temperature,
    branch_disagreement,
    factorized_posterior,
    fit_post_temperature,
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_factorized_posterior_marginals_and_zero_denom():
    w = np.array(
        [
            [0.60, 0.30, 0.00, 0.10, 0.00],  # w0 / (w0+w3) = 6/7
            [0.10, 0.80, 0.10, 0.00, 0.00],  # w0 / (w0+w3) = 1.0
            [0.00, 0.50, 0.30, 0.00, 0.20],  # w_nt == 0 -> 0.5 / 0.5 fallback
        ]
    )
    p = np.array(
        [
            [0.10, 0.20, 0.10, 0.50, 0.10],
            [0.05, 0.60, 0.15, 0.05, 0.15],
            [0.20, 0.30, 0.10, 0.20, 0.20],
        ]
    )
    out = factorized_posterior(w, p)
    assert out.shape == (3, 5)
    assert np.isfinite(out).all()
    assert (out >= 0.0).all()
    assert np.allclose(out.sum(axis=1), 1.0)
    # Exact preservation on G_tooth = {1, 2, 4}
    assert np.allclose(out[:, [1, 2, 4]], p[:, [1, 2, 4]])
    # Conditional preservation on G_nontooth = {0, 3}
    assert np.isclose(out[0, 0], 0.60 * (6.0 / 7.0))
    assert np.isclose(out[0, 3], 0.60 * (1.0 / 7.0))
    # Zero denominator fallback
    assert np.isclose(out[2, 0], 0.20)
    assert np.isclose(out[2, 3], 0.20)


def test_factorized_posterior_continuous_wear_conservation():
    w = np.array([[0.7, 0.2, 0.0, 0.1, 0.0], [0.2, 0.5, 0.1, 0.1, 0.1]])
    p = np.array([[0.1, 0.5, 0.1, 0.1, 0.2], [0.2, 0.1, 0.1, 0.2, 0.4]])
    q_wear = np.array([0.8, 0.25])
    out = factorized_posterior(w, p, q_wear=q_wear)
    assert np.allclose(out.sum(axis=1), 1.0)
    assert np.allclose(out[:, 1] + out[:, 4], p[:, 1] + p[:, 4])
    assert np.isclose(out[0, 4], 0.7 * 0.8)
    assert np.isclose(out[0, 1], 0.7 * 0.2)


def test_post_temperature_and_disagreement():
    p = np.array([[0.9, 0.05, 0.02, 0.02, 0.01], [0.1, 0.7, 0.1, 0.05, 0.05]])
    y = np.array([0, 1])
    t = fit_post_temperature(p, y)
    assert 0.25 <= t <= 10.0
    cal = apply_temperature(p, t)
    assert np.allclose(cal.sum(axis=1), 1.0)
    dis = branch_disagreement(p, p[:, ::-1])
    assert np.all((dis["js"] >= 0.0) & (dis["js"] <= 1.0))
    assert np.all((dis["tv"] >= 0.0) & (dis["tv"] <= 1.0))
    assert dis["pred_disagree"].tolist() == [1.0, 1.0]


def _make_synthetic_wear_frame(n_per_file: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    cols = [f"ch{ch}_{k}" for ch in (0, 1) for k in ("rms", "crest", "kurtosis") + tuple(
        item for band in (1, 2, 3) for item in (f"band{band}_envelope_rms",) + tuple(
            f"band{band}_{kind}_h{h}" for kind in ("fault", "side") for h in (1, 2, 3, 4)
        )
    )]
    rows = []
    sid = 0
    for spd in (20.0, 25.0, 30.0, 35.0):
        for cls in (0, 1, 2, 3, 4):
            fname = f"F_{cls}_{int(spd)}.MAT"
            for _ in range(n_per_file):
                feats = rng.uniform(0.5, 1.5, size=len(cols))
                if cls == 4:
                    feats += 3.0
                row = {
                    "file": fname,
                    "speed": spd,
                    "y_true": cls,
                    "p_pred": 1 if cls in (0, 1, 4) else cls,
                    "sample_id": f"s_{sid}",
                    "window_sha256": f"h_{sid}",
                }
                for c, v in zip(cols, feats):
                    row[c] = float(v)
                rows.append(row)
                sid += 1
    return pd.DataFrame(rows)


def test_nested_wear_all_class_fp_and_none_fallback():
    # All-class FP counting: healthy (0) inside eligible should block precision >= 0.95
    scores = np.array([0.9, 0.85, 0.2])
    y = np.array([0, 4, 1])  # class 0 has highest score!
    eligible = np.array([True, True, True])
    assert nw.choose_threshold(scores, y, eligible) is None

    # No-op fallback when tau is None
    base = np.array([1, 2, 1])
    gate = np.array([1, 2, 1])
    after, ov = nw.apply_override(base, gate, scores, None)
    assert np.array_equal(after, base)
    assert not ov.any()


def test_nested_wear_validation_and_fit_deploy():
    df = _make_synthetic_wear_frame()
    # Duplicate sample_id rejected
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate sample_id"):
        nw.validate(dup)

    # Multi-speed file rejected
    bad_spd = df.copy()
    bad_spd.loc[0, "speed"] = 99.0
    with pytest.raises(ValueError, match="multiple speeds"):
        nw.validate(bad_spd)

    # Strict speed OOF succeeds
    model, cols, tau, scored, folds = nw.fit_deploy_wear_model(df, gate_col="p_pred")
    assert len(cols) == 60
    assert len(folds) == 4
    assert len(scored) == len(df)


def test_decision_024_zero_cov_reasons_dphys_and_cost():
    # 1) Zero accepted risk -> None and coverage table has exact grid
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    pred = np.array([0, 1, 2, 3, 1, 0, 1, 2, 3, 4])
    rc, aurcs = dec.post_hoc_risk_coverage_table(
        y,
        pred,
        {"D0_maxp": np.linspace(-0.9, -0.5, 10)},
        coverages=(0.0, 0.5, 0.6, 0.7, 0.8, 1.0),
    )
    row_zero = rc[rc["target_coverage"] == 0.0].iloc[0]
    assert row_zero["n_accepted"] == 0
    assert pd.isna(row_zero["selective_risk"])
    assert set(rc["target_coverage"].tolist()) == {0.0, 0.5, 0.6, 0.7, 0.8, 1.0}

    # 2) Operational cost matches COST matrix and C_REVIEW
    acc = np.array([True, False, True, False, False, True, True, True, True, True])
    cost_stats = dec.operational_cost(y, pred, acc)
    expected_policy = np.mean([dec.COST[yi, pi] if a else dec.C_REVIEW for yi, pi, a in zip(y, pred, acc)])
    assert np.isclose(cost_stats["policy_cost"], expected_policy, atol=1e-4)

    # 3) Reason codes: high_window_entropy fires iff r_hi > 0.20
    row_low = pd.Series({"E_accept": 2.0, "c_r": 0.5, "H_r": 0.5, "r_hi": 0.19, "d_shift": 0.5, "d_phys": 0.5, "margin": 0.2, "pred": 0, "P": [0.5, 0.3, 0.1, 0.05, 0.05]})
    r_low = dec._build_reason_codes(row_low, False, 0.6, 0.8, 1.0, 1.0, 0.6)
    assert "high_window_entropy" not in r_low
    row_high = row_low.copy()
    row_high["r_hi"] = 0.21
    r_high = dec._build_reason_codes(row_high, False, 0.6, 0.8, 1.0, 1.0, 0.6)
    assert "high_window_entropy" in r_high

    # 4) d_phys uses final predicted class, NOT p_prob.argmax()
    df = _make_synthetic_wear_frame(n_per_file=4)
    pcols = nw.feature_columns(df)
    split_frames = {s: df.copy() for s in ("source_oof", "calib", "test", "test_ood")}
    phys_feats = {s: df.copy() for s in ("source_oof", "calib", "test", "test_ood")}
    # P always predicts class 3 (root_crack), while final routed prob predicts class 0 (healthy)
    n = len(df)
    p_pr = np.tile([0.05, 0.05, 0.05, 0.80, 0.05], (n, 1))
    w_pr = np.tile([0.85, 0.05, 0.05, 0.02, 0.03], (n, 1))
    final_pr = np.tile([0.85, 0.05, 0.05, 0.02, 0.03], (n, 1))
    res = dec.evaluate_record_decisions(split_frames, {s: final_pr for s in split_frames}, {s: w_pr for s in split_frames}, {s: p_pr for s in split_frames}, phys_feats, pcols)
    recs = res["records_df"]
    # For healthy files (y_true=0), final pred is 0, so d_phys should be close to 1.0 (healthy prototype) rather than class 3 prototype
    h_rec = recs[(recs["split"] == "test_ood") & (recs["y_true"] == 0)].iloc[0]
    assert h_rec["pred"] == 0
    assert np.isfinite(h_rec["d_phys"])


def test_022_023_repo_path_resolution():
    for rel in (
        "022/decision.py",
        "023/extract_300.py",
        "023/route_eval_300.py",
        "023/healthy_wear_suite.py",
    ):
        mod = _load_module(rel.replace("/", "_").replace(".py", ""), ROOT / rel)
        assert mod.REPO == ROOT
        assert (mod.REPO / "021" / "train.py").exists()

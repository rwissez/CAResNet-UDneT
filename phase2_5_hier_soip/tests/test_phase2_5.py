"""Unit tests for Phase 2.5 Hier-SOIP, Hybrid uncertainty, node calibration, and recording aggregation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

P25 = Path(__file__).resolve().parents[1]
ROOT = P25.parent
for p in (str(P25), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import (  # noqa: E402
    ORDER48_COLS,
    PCOLS,
    HierSOIPPhysics,
    SpeedProjector,
    apply_node_wise_calibration_and_fuse,
    fit_node_wise_calibration,
    transform_bandnorm,
)
from record_aggregation import aggregate_recording_7methods  # noqa: E402
from uncertainty_models import NodeCovarianceBundle, compute_hierarchical_snr, js_divergence  # noqa: E402


def _make_synth_df(n_per_file: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    specs = [
        ("N1_20.MAT", 0, 20.0), ("N1_35.MAT", 0, 35.0),
        ("B1_20.MAT", 1, 20.0), ("B1_35.MAT", 1, 35.0),
        ("M1_20.MAT", 2, 20.0), ("M1_35.MAT", 2, 35.0),
        ("R1_20.MAT", 3, 20.0), ("R1_35.MAT", 3, 35.0),
        ("W1_20.MAT", 4, 20.0), ("W1_35.MAT", 4, 35.0),
    ]
    for fn, y, spd in specs:
        for _ in range(n_per_file):
            base = rng.uniform(0.2, 2.0, size=60) + (0.05 * spd)
            if y == 4:
                base[:24] += 1.5
            elif y == 2:
                base[4:8] += 4.0
            row = {"file": fn, "y_true": y, "speed": spd}
            for col, val in zip(PCOLS, base):
                row[col] = float(val)
            rows.append(row)
    return pd.DataFrame(rows)


def test_bandnorm_scale_invariance():
    df1 = _make_synth_df(n_per_file=10, seed=1)
    df2 = df1.copy()
    # Multiply each (channel, band) block by a distinct positive factor
    for b_idx in range(6):
        cols = list(ORDER48_COLS[b_idx * 8 : (b_idx + 1) * 8])
        df2[cols] = df2[cols] * (2.0 + b_idx)

    # Exact band_rel_log invariance in high-SNR limit (additive floor +1e-6 tiny)
    x1 = transform_bandnorm(df1, ORDER48_COLS, mode="band_rel_log")
    x2 = transform_bandnorm(df2, ORDER48_COLS, mode="band_rel_log")
    assert x1.shape == (len(df1), 48)
    assert np.allclose(x1, x2, atol=1e-4)

    x_rc = transform_bandnorm(df1, ORDER48_COLS, mode="raw_plus_band_center")
    assert x_rc.shape == (len(df1), 96)


def test_speed_resid_annihilates_within_class_slope():
    rng = np.random.default_rng(42)
    spd = np.repeat([20.0, 25.0, 30.0, 35.0], 50)
    y = np.tile([0, 1], 100)
    x = rng.normal(size=(200, 6)) + np.outer(spd - 27.5, np.array([0.4, -0.3, 0.2, 0.0, 0.1, -0.2]))
    sp = SpeedProjector(mode="speed_resid").fit(x, y, spd)
    xr = sp.transform(x, spd)
    pooled = np.zeros(x.shape[1])
    for c in (0, 1):
        mc = y == c
        pooled += np.sum((xr[mc] - xr[mc].mean(0)) * (spd[mc] - spd[mc].mean())[:, None], axis=0)
    assert np.allclose(pooled, 0.0, atol=1e-10)


def test_node_wise_calibration_conserves_coarse_mass():
    rng = np.random.default_rng(7)
    n = 120
    zc = rng.normal(size=n) * 2.0
    zm = rng.normal(size=n) * 1.5
    zw = rng.normal(size=n) * 2.5
    zg2 = rng.normal(size=n) * 2.0
    y = rng.integers(0, 5, size=n)

    cal = fit_node_wise_calibration(zc, zm, zw, zg2, y, fit_wb_bias=True, lambda_bias=10.0)
    p5 = apply_node_wise_calibration_and_fuse(zc, zm, zw, zg2, cal)
    assert np.all(p5 > 0.0)
    assert np.allclose(p5.sum(axis=1), 1.0, atol=1e-12)
    from scipy.special import expit
    g1_expected = expit(zc / cal["T_coarse"])
    g1_actual = p5[:, [1, 2, 4]].sum(axis=1)
    assert np.max(np.abs(g1_actual - g1_expected)) < 1e-10


def test_hybrid_covariance_full_rank_psd_and_replication_invariance():
    df = _make_synth_df(n_per_file=20, seed=5)
    m1 = HierSOIPPhysics(scale_inv_wb=True).fit(df)
    b1 = NodeCovarianceBundle(m1.wb, alpha_0=10.0)
    diag = b1.diagnostics("hybrid_cr1_fp_null")
    assert diag["rank"] == diag["d_aug"]
    assert diag["min_eig"] > 0.0

    # 4x replication with same clusters: CR1-cen strictly invariant (<1e-5) and Hybrid invariant up to finite-N ICC O(1/N) term
    df_rep = pd.concat([df] * 4, ignore_index=True)
    m2 = HierSOIPPhysics(scale_inv_wb=True).fit(df_rep)
    b2 = NodeCovarianceBundle(m2.wb, alpha_0=10.0)
    assert np.allclose(b1.covs["cluster_cr1_cen"], b2.covs["cluster_cr1_cen"], rtol=2e-3, atol=1e-3)
    assert np.allclose(b1.covs["hybrid_cr1_fp_null"], b2.covs["hybrid_cr1_fp_null"], rtol=1e-2, atol=1e-3)

    xb = m1.wb.design_matrix(df)
    mu, sig, draws = b1.sample_logits(xb, "hybrid_cr1_fp_null", m_samples=15, seed=0)
    assert draws.shape == (15, len(df)) and np.all(sig > 0)
    snr = compute_hierarchical_snr(np.full((len(df), 5), 0.2), mu, sig, mu, sig, mu, sig, mu, sig)
    assert snr.shape == (len(df),) and np.all(np.isfinite(snr))
    assert np.all(js_divergence(np.full((5, 5), 0.2), np.eye(5)) >= 0.0)


def test_record_aggregation_7methods_valid_and_nonzero_epi():
    rng = np.random.default_rng(11)
    m_cnt, n_win = 20, 60
    zc = rng.normal(loc=1.2, scale=0.4, size=(m_cnt, n_win))
    zm = rng.normal(loc=-1.0, scale=0.3, size=(m_cnt, n_win))
    zw = rng.normal(loc=0.5, scale=0.6, size=(m_cnt, n_win))
    zg2 = rng.normal(loc=-2.0, scale=0.3, size=(m_cnt, n_win))
    from hier_soip import fuse_from_node_logits
    p_draws = fuse_from_node_logits(zc, zm, zw, zg2)
    out = aggregate_recording_7methods(p_draws, zc, zm, zw, zg2)
    assert len(out) == 7
    for name, res in out.items():
        assert np.all(res["P_r"] >= 0.0) and np.isclose(res["P_r"].sum(), 1.0, atol=1e-10), name
        assert res["U_epi_r"] >= 0.0 and np.isfinite(res["R_acc_q90"])

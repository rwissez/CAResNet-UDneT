"""Unit and invariant verification tests for Branch 026."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_DIR_024 = _ROOT / "024"
_DIR_026 = _ROOT / "026"
for _p in (str(_DIR_024), str(_DIR_026)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alignment_026 import (  # noqa: E402
    MeanAligner,
    extract_spectral_energy_ratios,
)
from calibration_026 import (  # noqa: E402
    TAU_REF_E2B,
    HierarchicalWBCalibrator,
    QuadraticRegBCTS,
    apply_shift_mod_temperature,
)
from decision_026 import (  # noqa: E402
    decide_record_priority,
    uniform_expected_costs,
)
from reassess_16rev import extract_16rev_record_features  # noqa: E402
from routing_factorized import apply_temperature, factorized_posterior  # noqa: E402


def test_exact_e2b_reduction():
    rng = np.random.default_rng(0)
    w = rng.dirichlet(np.ones(5), size=32)
    p = rng.dirichlet(np.ones(5), size=32)
    q = rng.uniform(0.05, 0.95, size=32)
    u = rng.normal(size=(32, 60))

    al = MeanAligner(alpha=0.0).fit(u, u + 1.5, alpha=0.0)
    assert np.allclose(al.transform(u), u, atol=1e-12)

    cal = HierarchicalWBCalibrator()
    cal.tau_wb = 1.0
    cal.b_wb = 0.0
    cal.t_post = 1.0 / TAU_REF_E2B
    cal._fitted = True

    p_026 = cal.predict_proba(w, p, q)
    p_024 = apply_temperature(factorized_posterior(w, p, q_wear=q), 1.0 / TAU_REF_E2B)
    assert np.max(np.abs(p_026 - p_024)) < 1e-12

    spec = importlib.util.spec_from_file_location("t021", _ROOT / "021" / "train.py")
    t21 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t21)
    from alignment_026 import PCOLS
    assert list(PCOLS) == list(t21.PCOLS)


def test_mean_alignment_isometry():
    rng = np.random.default_rng(1)
    u_src = rng.normal(size=(40, 60))
    u_tgt = rng.normal(loc=2.5, size=(20, 60))
    d_raw = np.linalg.norm(u_tgt[:, None, :] - u_tgt[None, :, :], axis=-1)
    for alpha in (0.0, 0.5, 1.0):
        al = MeanAligner(alpha=alpha).fit(u_src, u_tgt, alpha=alpha)
        u_al = al.transform(u_tgt)
        d_al = np.linalg.norm(u_al[:, None, :] - u_al[None, :, :], axis=-1)
        assert np.max(np.abs(d_raw - d_al)) < 1e-12


def test_asymptotic_gain_invariance():
    rng = np.random.default_rng(2)
    u_raw = rng.uniform(0.5, 5.0, size=(16, 60))
    eps = 1e-12
    v_ref = extract_spectral_energy_ratios(u_raw, eps=0.0)
    for kappa in (0.01, 0.1, 10.0, 100.0):
        v_scaled = extract_spectral_energy_ratios(u_raw * kappa, eps=eps)
        # Band ratios (0..5) must satisfy error <= eps / (kappa^2 * E_tot)
        err_band = np.max(np.abs(v_scaled[:, 0:6] - v_ref[:, 0:6]))
        assert err_band < 1e-6


def test_bcts_convexity_and_zero_sum():
    rng = np.random.default_rng(3)
    p_base = rng.dirichlet(np.ones(5) * 2.0, size=200)
    y = rng.integers(0, 5, size=200)
    c1 = QuadraticRegBCTS().fit(p_base, y, lam_tau=0.1, lam_b=0.1, init_params=np.array([0.3, 1.0, -1.0, 0.5, -0.5, 0.0]))
    c2 = QuadraticRegBCTS().fit(p_base, y, lam_tau=0.1, lam_b=0.1, init_params=np.array([2.5, -0.8, 0.4, 0.2, 0.1, 0.1]))
    assert abs(c1.tau - c2.tau) < 1e-4
    assert np.max(np.abs(c1.b - c2.b)) < 1e-4
    assert abs(float(np.sum(c1.b))) < 1e-8
    assert 0.1 <= c1.tau <= 4.0


def test_b1_partition_preservation():
    rng = np.random.default_rng(4)
    w = rng.dirichlet(np.ones(5), size=120)
    p = rng.dirichlet(np.ones(5), size=120)
    q = rng.uniform(0.05, 0.95, size=120)
    y = rng.integers(0, 5, size=120)
    y[:20] = 1
    y[20:40] = 4

    cal = HierarchicalWBCalibrator().fit(w, p, q, y, lam_tau_wb=0.1, lam_b_wb=0.1)
    p_base = factorized_posterior(w, p, q_wear=q)
    p_hier = cal.predict_unscaled_hier(w, p, q)

    assert np.max(np.abs((p_hier[:, 1] + p_hier[:, 4]) - (p_base[:, 1] + p_base[:, 4]))) < 1e-12
    assert np.max(np.abs((p_hier[:, 0] + p_hier[:, 3]) - (p_base[:, 0] + p_base[:, 3]))) < 1e-12
    assert np.allclose(p_hier.sum(axis=1), 1.0, atol=1e-12)


def test_uniform_limit_and_cost_safety():
    u_costs = uniform_expected_costs()
    assert np.allclose(u_costs, np.array([7.60, 2.60, 2.80, 2.60, 3.00]), atol=1e-12)
    assert float(np.min(u_costs)) == pytest.approx(2.60)

    p_hier = np.array([[0.90, 0.04, 0.02, 0.02, 0.02]])
    p_lim, _ = apply_shift_mod_temperature(p_hier, np.array([1e6]), t_post=2.0, beta=0.1, d_0=5.0)
    assert np.allclose(p_lim[0], np.full(5, 0.2), atol=1e-4)

    # Priority 1 severe shift must preempt accept even when E_accept == 0
    dec = decide_record_priority(
        p_r=np.array([0.999, 0.001, 0.0, 0.0, 0.0]),
        d_r=50.0,
        tau_shift=10.0,
        tau_conf=0.5,
    )
    assert dec["action"] == "human_review"
    assert dec["reason"] == "priority1_severe_shift"


def test_16rev_resolution_smoke():
    rng = np.random.default_rng(5)
    t = np.arange(30 * 2048 + 2048) / 48000.0
    sig = np.stack([np.sin(2 * np.pi * 62.5 * t) + 0.1 * rng.normal(size=len(t)),
                    np.cos(2 * np.pi * 62.5 * t) + 0.1 * rng.normal(size=len(t))], axis=0)
    wins = np.stack([sig[:, i * 2048 : i * 2048 + 4096] for i in range(30)], axis=0)
    feats16 = extract_16rev_record_features(wins, speed_hz=20.0, fs=48000, max_segments=2)
    assert feats16.ndim == 2 and feats16.shape[1] == 60
    assert np.isfinite(feats16).all()


def test_no_test_ood_leakage():
    # Static check: 026 core alignment/calibration fit functions only accept two datasets (train, calib)
    src_code = (_DIR_026 / "run_026.py").read_text(encoding="utf-8")
    assert "MeanAligner" in src_code
    assert 'fit(u_p_map["source_oof"], u_p_map["calib"]' in src_code
    assert 'fit(\n        w_raw["calib"]' in src_code
    assert 'fit(a2_raw["calib"]' in src_code

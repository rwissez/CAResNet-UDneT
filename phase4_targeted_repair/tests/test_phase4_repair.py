"""Phase 4 unit, mathematical consistency, standalone inference, and immutability tests."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

P4_DIR = Path(__file__).resolve().parents[1]
ROOT = P4_DIR.parent
P3_DIR = ROOT / "phase3_unified_diagnosis"
for p in (str(ROOT), str(P4_DIR), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import PCOLS, fuse_from_node_logits  # noqa: E402
from inference_v2 import WindGearDiagnosticEngineV2  # noqa: E402
from policy_v2 import default_policy_v2_config, evaluate_policy_v2_for_record  # noqa: E402
from repairs import SpeedProjectorV2, extract_coarse_features_from_60  # noqa: E402


def test_dimless_envelope_ratios_gain_invariant() -> None:
    rng = np.random.default_rng(42)
    r60 = rng.uniform(0.05, 5.0, size=(32, 60))
    f54_base = extract_coarse_features_from_60(r60, "dimless54")
    f58_base = extract_coarse_features_from_60(r60, "dimless58")
    assert f54_base.shape == (32, 54)
    assert f58_base.shape == (32, 58)
    assert np.isfinite(f58_base).all()

    r60_scaled = r60.copy()
    for ch in ("ch0", "ch1"):
        for b in (1, 2, 3):
            r60_scaled[:, PCOLS.index(f"{ch}_band{b}_envelope_rms")] *= 7.5
    f54_scaled = extract_coarse_features_from_60(r60_scaled, "dimless54")
    assert np.max(np.abs(f54_base[:, 48:54] - f54_scaled[:, 48:54])) < 1e-12


def test_speedproj_tanh_strictly_bounded() -> None:
    rng = np.random.default_rng(7)
    xs = rng.standard_normal((100, 48))
    y = (np.arange(100) % 2).astype(int)
    speeds = np.array([20.0, 25.0, 30.0, 35.0] * 25)
    sp = SpeedProjectorV2(mode="tanh", ridge_gamma=0.05, delta_max=7.5, beta_shrink=0.5).fit(xs, y, speeds)
    extreme = np.array([-50.0, 0.0, 27.5, 55.0, 200.0, 1000.0])
    offs = sp.speed_offset(extreme)
    assert np.all(np.abs(offs) <= 7.5 + 1e-12)
    assert offs[2] == pytest.approx(0.0, abs=1e-12)


def test_bundle_v2_covariance_psd_and_conservation() -> None:
    bdir = P4_DIR / "model_bundle_v2"
    assert (bdir / "artifact_manifest.json").exists()
    for fname in ("physics_v2.npz", "reassess_16rev_v2.npz"):
        z = np.load(bdir / fname, allow_pickle=False)
        for node in ("c", "m", "w"):
            cov = z[f"{node}_cov"]
            assert np.allclose(cov, cov.T, atol=1e-10)
            eigs = np.linalg.eigvalsh(cov)
            assert eigs.min() > 0.0
            rank = int(np.linalg.matrix_rank(cov))
            assert rank == cov.shape[0]
            cond = float(eigs.max() / eigs.min())
            assert np.isfinite(cond)
            if fname == "physics_v2.npz" and node == "c":
                assert cond < 5000.0  # Fixed from A0's 1.245e6 down to ~1523

    rng = np.random.default_rng(0)
    zc, zm, zw, zg2 = [rng.normal(size=(64, 50)) for _ in range(4)]
    probs = fuse_from_node_logits(zc, zm, zw, zg2)
    assert np.all(probs >= 0.0)
    assert np.max(np.abs(probs.sum(axis=-1) - 1.0)) < 1e-10


def test_policy_v2_guardrails() -> None:
    cfg = default_policy_v2_config()
    assert cfg["raw_shift_gating"] is False
    # Trigger reassessment via moderate risk + branch disagreement, then trip G1 guardrail (fin predicts Broken while W5 predicts Root Crack)
    init_stats = {
        "P_r_mean": np.array([0.05, 0.70, 0.05, 0.15, 0.05]),
        "P_r_draws": np.tile(np.array([0.05, 0.70, 0.05, 0.15, 0.05]), (32, 1)),
        "H_r": 0.60,
        "U_epi_r": 0.02,
        "snr_q10": 1.20,
        "d_js_mean": 0.35,
        "delta_g1_mean": 0.45,
        "P_w5_r_mean": np.array([0.02, 0.02, 0.01, 0.94, 0.01]),
    }
    ra_low_risk_g1 = {
        "P_r_mean": np.array([0.01, 0.96, 0.01, 0.01, 0.01]),
        "P_r_draws": np.tile(np.array([0.01, 0.96, 0.01, 0.01, 0.01]), (32, 1)),
        "H_r": 0.22,
        "U_epi_r": 0.005,
    }
    dec = evaluate_policy_v2_for_record("SYNTH.MAT", "2.0.0", init_stats, cfg, reassess_fn=lambda: ra_low_risk_g1)
    assert dec["reassessment_executed"] is True
    assert dec["final_action"] == "HUMAN_REVIEW"
    assert "G1_BLOCK_ACCEPT_G2_WAVEFORM_CONFLICT" in dec["triggered_rules"]


def test_phase3_bundle_untouched() -> None:
    mpath = P3_DIR / "model_bundle/artifact_manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for rel, info in manifest["artifacts"].items():
        fpath = P3_DIR / "model_bundle" / rel
        h = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert h == info["sha256"], f"Phase 3 artifact modified: {rel}"


def test_end_to_end_raw_mat_v2_and_invalid_inputs() -> None:
    eng = WindGearDiagnosticEngineV2(P4_DIR / "model_bundle_v2")
    w2_25 = ROOT / "data/wt_planetary/wear/2/W2_25.MAT"
    r2_45 = P3_DIR / "data_holdout_40_55/root_crack/2/R2_45.MAT"
    assert w2_25.exists() and r2_45.exists()

    rep_w = eng.diagnose_file(w2_25, speed_hz=25.0, m_samples=32, seed=0)
    d_w = rep_w.to_dict()
    assert d_w["schema_version"] == "1.0.0"
    assert d_w["model_version"] == "2.0.0"
    assert d_w["predicted_class"] == "wear"
    assert d_w["agent_action"] == "ACCEPT"
    assert abs(sum(d_w["record_probabilities"].values()) - 1.0) < 1e-4

    rep_r = eng.diagnose_file(r2_45, speed_hz=45.0, m_samples=32, seed=0)
    d_r = rep_r.to_dict()
    assert d_r["predicted_class"] == "root_crack"
    assert "HIGH_SPEED_EXPERIMENTAL_REGIME" in d_r["warnings"]

    with pytest.raises(ValueError):
        eng.diagnose_array(np.zeros((20000, 2)), sample_rate=48000, speed_hz=0.0)
    with pytest.raises(ValueError):
        eng.diagnose_array(np.zeros((20000, 2)), sample_rate=8000, speed_hz=25.0)

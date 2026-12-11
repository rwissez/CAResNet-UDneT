"""End-to-end reproducibility, mathematical invariant, and error-handling tests for Phase 3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

P3_DIR = Path(__file__).resolve().parents[1]
ROOT = P3_DIR.parent
for p in (str(ROOT), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import ORDER48_COLS, PCOLS, apply_node_wise_calibration_and_fuse, fuse_from_node_logits  # noqa: E402
from inference_pkg import SCHEMA_VERSION, WindGearDiagnosticEngine  # noqa: E402
from inference_pkg.engine import ORDER48_COLS as ORDER48_COLS_ENG  # noqa: E402
from inference_pkg.preprocessing import PCOLS_60, extract_waveform_windows  # noqa: E402
from run_phase2_5 import _assemble_scale_frames  # noqa: E402
from uncertainty_models import NodeCovarianceBundle  # noqa: E402
from unified_model import build_unified_physics, predict_w2_det_and_locked_mc, sample_antithetic_node_logits  # noqa: E402


@pytest.fixture(scope="module")
def bundle_dir() -> Path:
    b = P3_DIR / "model_bundle"
    if not (b / "artifact_manifest.json").exists():
        pytest.skip("model_bundle/ not exported yet")
    return b


@pytest.fixture(scope="module")
def engine(bundle_dir: Path) -> WindGearDiagnosticEngine:
    return WindGearDiagnosticEngine(bundle_dir, device="cpu")


def test_math_invariants_exact_partition_and_spd():
    """Verify schema order, partition-conserving calibration, and SPD normalization."""
    assert tuple(PCOLS_60) == tuple(PCOLS)
    assert tuple(ORDER48_COLS_ENG) == tuple(ORDER48_COLS)
    rng = np.random.default_rng(7)
    n = 120
    zc = rng.normal(size=n)
    zm = rng.normal(size=n)
    zw = rng.normal(size=n)
    zg2 = rng.normal(size=n)
    cal = {"T_coarse": 2.0, "T_miss": 0.8, "T_wb": 1.3, "b_wb": 0.0, "T_g2": 3.7}
    p = apply_node_wise_calibration_and_fuse(zc, zm, zw, zg2, cal)
    assert np.all(p > 0.0)
    assert np.max(np.abs(p.sum(axis=1) - 1.0)) < 1e-12
    # Exact coarse group mass invariance: sum(G1) == expit(zc / T_coarse)
    g1_exp = 1.0 / (1.0 + np.exp(-zc / cal["T_coarse"]))
    assert np.max(np.abs(p[:, [1, 2, 4]].sum(axis=1) - g1_exp)) < 1e-11


def test_end_to_end_raw_mat_reproducibility_no_labels(engine: WindGearDiagnosticEngine):
    """Process real raw .MAT files WITHOUT labels/caches and match scientific pipeline within tolerances."""
    cache_fd = ROOT / "full_data_study/cache"
    meta_df = pd.read_csv(cache_fd / "all_valid_meta.csv")
    phys_all = np.load(cache_fd / "all_valid_physics.npy")
    scale_indices = json.loads((cache_fd / "scale_indices.json").read_text(encoding="utf-8"))
    frames_all = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])
    z_pool = np.load(ROOT / "phase2_5_hier_soip/cache/pooled_gapgmp_all_valid.npz")

    # Fit scientific reference directly on source_oof
    full8 = build_unified_physics(ridge_gamma=0.05).fit(frames_all["source_oof"])
    cov8 = {k: NodeCovarianceBundle(n, alpha_0=10.0) for k, n in (("c", full8.coarse), ("m", full8.missing), ("w", full8.wb))}
    cal8 = engine.cal_cfg["node_wise_no_bias_8rev"]

    # Check both full raw .MAT physics + end-to-end prediction on a high-precision representative file (W2_25.MAT & N2_25.MAT)
    for sp_name, mat_rel, fname, spd in (
        ("test", "data/wt_split/test/wear/W2_25.MAT", "W2_25.MAT", 25.0),
        ("calib", "data/wt_split/calib/root_crack/R2_20.MAT", "R2_20.MAT", 20.0),
    ):
        mat_path = ROOT / mat_rel
        assert mat_path.exists(), f"Missing real .MAT test recording: {mat_path}"

        events = []
        rep = engine.diagnose_file(
            mat_path, speed_hz=spd, m_samples=128, seed=0, max_workers=8,
            progress_cb=lambda ev: events.append(ev["stage"]),
        )
        d = rep.to_dict()
        assert d["schema_version"] == SCHEMA_VERSION
        assert set(["loading", "windowing", "physics_progress", "waveform_progress", "uncertainty_fusion", "completed"]).issubset(set(events))
        assert d["predictive_uncertainty"]["aleatoric_conditional_entropy_null"] is None
        assert d["input_metadata"]["tachometer_signal"] is None
        assert abs(sum(d["record_probabilities"].values()) - 1.0) < 1e-4

        # Compare against scientific reference on identical file windows
        fr_sp = frames_all[sp_name]
        mf = fr_sp["file"].to_numpy() == fname
        ref_df = fr_sp.loc[mf].reset_index(drop=True)
        assert d["window_predictions"]["n_windows"] == len(ref_df)

        # Deterministic check via array path using exact extracted raw ch0/ch1 vs cache
        from inference_pkg.preprocessing import extract_centered_8rev_physics, load_raw_signal_and_metadata
        raw_2ch, _ = load_raw_signal_and_metadata(mat_path, speed_hz=spd)
        _, starts = extract_waveform_windows(raw_2ch[:, 0])
        phys8_live = extract_centered_8rev_physics(raw_2ch, starts[:16], spd, 48000, max_workers=1)
        phys8_ref = ref_df.loc[:15, list(PCOLS_60)].to_numpy(dtype=np.float32)
        assert np.max(np.abs(phys8_live - phys8_ref)) < 1e-4

        # Full scientific stochastic M=128 comparison
        _, _, zc_m = sample_antithetic_node_logits(cov8["c"], full8.coarse.design_matrix(ref_df), "hybrid_cr1_fp_null", 128, seed=1)
        _, _, zm_m = sample_antithetic_node_logits(cov8["m"], full8.missing.design_matrix(ref_df), "hybrid_cr1_fp_null", 128, seed=2)
        _, _, zw_m = sample_antithetic_node_logits(cov8["w"], full8.wb.design_matrix(ref_df), "hybrid_cr1_fp_null", 128, seed=3)
        rw = predict_w2_det_and_locked_mc(engine.head_g2, z_pool[f"pool_{sp_name}"][mf], torch.device("cpu"), m_samples=128, seed=0, lock_mask_across_windows=True)
        p_ref_mean = apply_node_wise_calibration_and_fuse(zc_m, zm_m, zw_m, rw["dz_samples"], cal8).mean(axis=0)
        p_ref_mean /= p_ref_mean.sum(axis=1, keepdims=True)
        p_live = np.asarray(d["window_predictions"]["probs"], dtype=np.float64)
        # Tolerance accounts for fp32 round-off + 5-decimal JSON rounding
        assert np.max(np.abs(p_live - p_ref_mean)) < 5e-4

        # Across independent seeds (seed=0 vs seed=1), window mean probs match tightly
        rep_s1 = engine.diagnose_file(mat_path, speed_hz=spd, m_samples=128, seed=1, max_workers=8)
        p_live_s1 = np.asarray(rep_s1.window_predictions["probs"], dtype=np.float64)
        assert np.mean(np.abs(p_live - p_live_s1)) < 5e-3


def test_invalid_and_incomplete_inputs(engine: WindGearDiagnosticEngine, tmp_path: Path):
    """Verify explicit structured failures for corrupted, short, 1-channel, or bad-rate inputs."""
    # NaN / Inf rejection
    bad_nan = np.ones((20000, 2), dtype=np.float32)
    bad_nan[100, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        engine.diagnose_array(bad_nan, sample_rate=48000, speed_hz=25.0)

    # Single-channel rejection
    with pytest.raises(ValueError, match="At least 2"):
        engine.diagnose_array(np.ones((20000,), dtype=np.float32), sample_rate=48000, speed_hz=25.0)

    # Short signal (< 8 revolutions = 15360 samples at 25 Hz / 48 kHz)
    with pytest.raises(ValueError, match="Signal too short"):
        engine.diagnose_array(np.random.randn(8000, 2).astype(np.float32), sample_rate=48000, speed_hz=25.0)

    # Negative/zero speed rejection
    with pytest.raises(ValueError, match="rotational speed_hz"):
        engine.diagnose_array(np.random.randn(20000, 2).astype(np.float32), sample_rate=48000, speed_hz=0.0)

    # Too-low sample rate (< 2 * 6300 = 12600 Hz)
    with pytest.raises(ValueError, match="sample_rate"):
        engine.diagnose_array(np.random.randn(20000, 2).astype(np.float32), sample_rate=10000, speed_hz=25.0)

    # Missing file rejection
    with pytest.raises(FileNotFoundError):
        engine.diagnose_file(tmp_path / "does_not_exist.mat", speed_hz=25.0)

"""Stage A verification: environment, real backend inference alignment, and malformed-input handling."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SHOWCASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SHOWCASE_DIR.parent
for p in (str(SHOWCASE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from workstation.backend_service import (  # noqa: E402
    get_system_metadata,
    run_diagnosis_from_file,
    validate_inputs,
)
from workstation.report_store import ReportStore, STORAGE_DISCARD  # noqa: E402


def test_required_dependencies_present():
    for mod in ("streamlit", "plotly", "matplotlib", "scipy", "torch", "sklearn", "pandas", "numpy", "sqlite3"):
        importlib.import_module(mod)


def test_system_metadata_matches_bundle_v2():
    meta = get_system_metadata()
    assert meta["bundle_version"] == "2.0.0"
    assert meta["schema_version"] == "1.0.0"
    assert meta["adapter_version"] == "2.1.0"
    assert "W_full.pt" in meta["manifest"]["artifacts"] or "checkpoints/W_full.pt" in meta["manifest"]["artifacts"]


def _assert_matches_golden(record: dict, raw_2ch: np.ndarray, golden_path: Path):
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    rep = record["backend_report"]
    assert rep["predicted_class"] == golden["predicted_class"]
    assert rep["agent_action"] == golden["agent_action"]
    assert rep["decision_evidence"]["triggered_rules"] == golden["decision_evidence"]["triggered_rules"]
    assert rep["decision_evidence"]["reassessment_executed"] == golden["decision_evidence"]["reassessment_executed"]
    assert rep["window_predictions"]["window_starts"] == golden["window_predictions"]["window_starts"]
    for cls, p_gold in golden["record_probabilities"].items():
        assert abs(rep["record_probabilities"][cls] - p_gold) < 1e-4
    assert len(raw_2ch) == rep["input_metadata"]["n_samples"]
    assert raw_2ch.shape[1] == 2


def test_real_inference_npy_matches_backend_golden(tmp_path):
    store = ReportStore(
        db_path=tmp_path / "hist.db",
        reports_dir=tmp_path / "reports",
        retained_dir=tmp_path / "retained",
    )
    npy_path = REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/W2_25_10s_real.npy"
    gold_path = REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/cli_demo_npy.json"

    record, raw_2ch = run_diagnosis_from_file(
        file_path=npy_path,
        upload_name=npy_path.name,
        source_type="existing_local_file",
        speed_hz=25.0,
        sample_rate=48000,
        channel_map=(0, 1),
        storage_policy=STORAGE_DISCARD,
        store=store,
    )
    _assert_matches_golden(record, raw_2ch, gold_path)
    assert record["backend_report"]["predicted_class"] == "wear"
    assert record["backend_report"]["agent_action"] == "ACCEPT"


def test_real_inference_mat_w2_25_and_r2_45_match_golden(tmp_path):
    store = ReportStore(
        db_path=tmp_path / "hist.db",
        reports_dir=tmp_path / "reports",
        retained_dir=tmp_path / "retained",
    )
    w2_mat = REPO_ROOT / "data/wt_split/test/wear/W2_25.MAT"
    w2_gold = REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/output_W2_25_mat.json"
    rec_w2, raw_w2 = run_diagnosis_from_file(
        file_path=w2_mat,
        upload_name=w2_mat.name,
        source_type="existing_local_file",
        speed_hz=25.0,
        sample_rate=None,
        channel_map=(0, 1),
        storage_policy=STORAGE_DISCARD,
        store=store,
    )
    _assert_matches_golden(rec_w2, raw_w2, w2_gold)
    assert rec_w2["backend_report"]["decision_evidence"]["reassessment_executed"] is True

    r2_mat = REPO_ROOT / "phase3_unified_diagnosis/data_holdout_40_55/root_crack/2/R2_45.MAT"
    r2_gold = REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/output_R2_45_mat.json"
    rec_r2, raw_r2 = run_diagnosis_from_file(
        file_path=r2_mat,
        upload_name=r2_mat.name,
        source_type="existing_local_file",
        speed_hz=45.0,
        sample_rate=None,
        channel_map=(0, 1),
        storage_policy=STORAGE_DISCARD,
        store=store,
    )
    _assert_matches_golden(rec_r2, raw_r2, r2_gold)
    assert "HIGH_SPEED_EXPERIMENTAL_REGIME" in rec_r2["backend_report"]["warnings"]


def test_invalid_inputs_and_missing_metadata_rejected(tmp_path):
    store = ReportStore(
        db_path=tmp_path / "hist.db",
        reports_dir=tmp_path / "reports",
        retained_dir=tmp_path / "retained",
    )
    with pytest.raises(ValueError, match="speed_hz"):
        validate_inputs("a.mat", 0.0, 48000, 0, 1)
    with pytest.raises(ValueError, match="采样率"):
        validate_inputs("a.npy", 25.0, None, 0, 1)
    with pytest.raises(ValueError, match="采样率"):
        validate_inputs("a.mat", 25.0, 12000, 0, 1)
    with pytest.raises(ValueError, match="两个不同的"):
        validate_inputs("a.mat", 25.0, 48000, 0, 0)

    # 1D signal, NaN signal, flat channel through run_diagnosis_from_file
    bad_1d = tmp_path / "bad_1d.npy"
    np.save(bad_1d, np.ones(20000, dtype=np.float32))
    with pytest.raises(ValueError, match="2 vibration channels"):
        run_diagnosis_from_file(bad_1d, "bad_1d.npy", "uploaded_file", 25.0, 48000, store=store)

    bad_nan = tmp_path / "bad_nan.npy"
    arr = np.random.default_rng(0).normal(size=(20000, 2)).astype(np.float32)
    arr[10, 1] = np.nan
    np.save(bad_nan, arr)
    with pytest.raises(ValueError, match="NaN or Inf"):
        run_diagnosis_from_file(bad_nan, "bad_nan.npy", "uploaded_file", 25.0, 48000, store=store)

    bad_flat = tmp_path / "bad_flat.npy"
    arr2 = np.random.default_rng(1).normal(size=(20000, 2)).astype(np.float32)
    arr2[:, 1] = 0.0
    np.save(bad_flat, arr2)
    with pytest.raises(ValueError, match="near-zero variance"):
        run_diagnosis_from_file(bad_flat, "bad_flat.npy", "uploaded_file", 25.0, 48000, store=store)

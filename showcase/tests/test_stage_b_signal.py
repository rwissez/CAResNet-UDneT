"""Stage B verification: linked window-to-signal alignment, FFT/PSD spectrum, and Plotly chart integrity."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

SHOWCASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SHOWCASE_DIR.parent
for p in (str(SHOWCASE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from workstation.backend_service import get_signal_for_record, run_diagnosis_from_file  # noqa: E402
from workstation.charts import (  # noqa: E402
    compute_fft_and_psd,
    compute_time_domain_metrics,
    extract_window_slice,
    fig_signal_quality,
    fig_uncertainty_traces,
    fig_waveform_overview,
    fig_window_heatmap,
    fig_window_spectrum,
    fig_window_waveform,
)
from workstation.report_store import ReportStore, STORAGE_DISCARD  # noqa: E402


def test_stage_b_window_signal_alignment_and_charts(tmp_path):
    store = ReportStore(tmp_path / "h.db", tmp_path / "r", tmp_path / "ret")
    npy_path = REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/W2_25_10s_real.npy"
    record, raw_2ch = run_diagnosis_from_file(
        file_path=npy_path,
        upload_name=npy_path.name,
        source_type="uploaded_file",
        speed_hz=25.0,
        sample_rate=48000,
        store=store,
        storage_policy=STORAGE_DISCARD,
    )
    rep = record["backend_report"]
    wp = rep["window_predictions"]
    starts = wp["window_starts"]
    wlen = wp["window_length"]
    fs = rep["input_metadata"]["sample_rate_hz"]
    probs = np.asarray(wp["probs"])
    ent = rep["predictive_uncertainty"]["window_entropy_series"]
    mi = rep["parameter_uncertainty"]["window_epistemic_mi_series"]
    snr = rep["parameter_uncertainty"]["window_snr_z_series"]

    # Pick most uncertain window (max entropy)
    idx = int(np.argmax(ent))
    seg, s0, s1 = extract_window_slice(raw_2ch, starts[idx], wlen)
    assert s0 == starts[idx]
    assert s1 == starts[idx] + wlen
    assert seg.shape == (wlen, 2)
    assert np.array_equal(seg, raw_2ch[starts[idx] : starts[idx] + wlen])

    td = compute_time_domain_metrics(raw_2ch, s0, s1)
    assert list(td["通道"]) == ["CH0", "CH1"]
    assert (td["RMS"] > 0).all()

    spec = compute_fft_and_psd(seg[:, 0], fs=fs)
    assert spec["freqs_fft"][0] == 0.0
    assert abs(spec["freqs_fft"][-1] - fs / 2.0) < 1e-6
    assert len(spec["amp_fft"]) == len(spec["freqs_fft"])
    assert (spec["psd"] >= 0).all()

    # Confirm all Plotly figures construct cleanly with non-empty data
    assert len(fig_window_heatmap(probs, starts, fs, idx).data) == 1
    assert len(fig_uncertainty_traces(ent, mi, snr, idx).data) == 3
    assert len(fig_waveform_overview(raw_2ch, fs, s0, wlen).data) == 2
    assert len(fig_window_waveform(seg, s0, fs).data) == 2
    f_sp, f_env = fig_window_spectrum(spec, speed_hz=25.0, fs=fs)
    assert len(f_sp.data) == 2 and f_env is not None and len(f_env.data) == 1
    assert len(fig_signal_quality(rep["signal_quality"]).data) == 3

    # Also test graceful signal retrieval when unretained & evicted from RAM cache
    rec_missing = dict(record)
    rec_missing["run_id"] = "evicted_missing_id"
    rec_missing["frontend_metadata"] = {**record["frontend_metadata"], "retained_signal_path": None}
    assert get_signal_for_record(rec_missing) is None

"""Branch 026 operational 16-revolution angle-domain physics reassessment.

Reuses constants and filter parameters from 012/physical.py with revolutions=16
(order resolution = 1/16 = 0.0625X, bin half-width = 0.0625X) without modifying
012/physical.py.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, hilbert, sosfiltfilt

_ROOT = Path(__file__).resolve().parents[1]
_PHYS_SPEC = importlib.util.spec_from_file_location("phys012", _ROOT / "012" / "physical.py")
_PHYS012 = importlib.util.module_from_spec(_PHYS_SPEC)
_PHYS_SPEC.loader.exec_module(_PHYS012)

BANDS = _PHYS012.BANDS
FAULT_ORDER = _PHYS012.FAULT_ORDER
CARRIER_ORDER = _PHYS012.CARRIER_ORDER
HARMONICS = _PHYS012.HARMONICS
POINTS_PER_REV = _PHYS012.POINTS_PER_REV
SAMPLE_RATE = _PHYS012.SAMPLE_RATE

_DIR_026 = Path(__file__).resolve().parent
if str(_DIR_026) not in sys.path:
    sys.path.insert(0, str(_DIR_026))
from alignment_026 import PCOLS  # noqa: E402


def physical_features_nrev(
    x: np.ndarray,
    speed: float,
    fs: int = SAMPLE_RATE,
    revolutions: int = 16,
    points_per_rev: int = POINTS_PER_REV,
    fault_order: float = FAULT_ORDER,
    carrier_order: float = CARRIER_ORDER,
) -> dict[str, float]:
    """Compute angle-domain envelope order features over `revolutions` shaft turns."""
    if (
        x.ndim != 1
        or not np.isfinite(x).all()
        or speed <= 0
        or fs <= 2 * BANDS[-1][1]
        or fault_order <= 0
        or carrier_order <= 0
        or fault_order * max(HARMONICS) + carrier_order > 20
        or revolutions < 1
    ):
        raise ValueError("invalid waveform, speed, revolutions, or sample rate")

    x = x.astype(np.float64) - np.mean(x)
    n_needed = int(np.ceil(revolutions * fs / speed))
    if len(x) < n_needed:
        raise ValueError(f"need {n_needed} samples for {revolutions} revolutions at {speed} Hz, got {len(x)}")
    x = x[:n_needed]
    time = np.arange(len(x)) / fs
    angle_time = np.arange(revolutions * points_per_rev) / (points_per_rev * speed)
    orders = np.fft.rfftfreq(len(angle_time), d=1.0 / points_per_rev)
    bin_hw = 1.0 / float(revolutions)  # 0.0625X at revolutions=16 vs 0.125X at 8

    rms = float(np.sqrt(np.mean(x * x)))
    result: dict[str, float] = {
        "rms": rms,
        "crest": float(np.max(np.abs(x)) / max(rms, 1e-12)),
        "kurtosis": float(np.mean(x**4) / max(rms**4, 1e-12)),
    }
    for band_index, band in enumerate(BANDS, 1):
        sos = butter(4, band, fs=fs, btype="bandpass", output="sos")
        filtered = sosfiltfilt(sos, x)
        envelope = np.abs(hilbert(filtered))
        aligned = np.interp(angle_time, time, envelope)
        aligned -= aligned.mean()
        spectrum = np.abs(np.fft.rfft(aligned * np.hanning(len(aligned))))
        floor = float(np.sqrt(np.mean(spectrum[(orders >= 0.5) & (orders <= 20)] ** 2))) + 1e-12
        result[f"band{band_index}_envelope_rms"] = float(np.sqrt(np.mean(aligned**2)))
        for harmonic in HARMONICS:
            target = fault_order * harmonic
            center = np.abs(orders - target) <= bin_hw
            side = (np.abs(orders - (target - carrier_order)) <= bin_hw) | (
                np.abs(orders - (target + carrier_order)) <= bin_hw
            )
            result[f"band{band_index}_fault_h{harmonic}"] = float(np.max(spectrum[center]) / floor)
            result[f"band{band_index}_side_h{harmonic}"] = float(np.mean(spectrum[side]) / floor)
    return result


def stitch_stride_windows(record_windows: np.ndarray, stride: int = 2048) -> np.ndarray:
    """Reconstruct contiguous [L, C] signal from overlapping [N_r, C, L_win] windows."""
    w = np.asarray(record_windows, dtype=np.float64)
    if w.ndim != 3 or w.shape[0] < 1:
        raise ValueError(f"Expected [N_r, C, L_win], got {w.shape}")
    parts = [w[0].T]  # [L_win, C]
    for i in range(1, w.shape[0]):
        parts.append(w[i, :, -stride:].T)
    return np.concatenate(parts, axis=0)


def _features_dict_to_row(ch0: dict[str, float], ch1: dict[str, float]) -> np.ndarray:
    merged = {f"ch0_{k}": v for k, v in ch0.items()}
    merged.update({f"ch1_{k}": v for k, v in ch1.items()})
    return np.array([merged[col] for col in PCOLS], dtype=np.float64)


def extract_16rev_record_features(
    record_windows: np.ndarray,
    speed_hz: float,
    fs: int = SAMPLE_RATE,
    stride: int = 2048,
    max_segments: int = 16,
) -> np.ndarray:
    """Extract [K, 60] raw 16-rev physics features from stitched [N_r, 2, 4096] windows."""
    contig = stitch_stride_windows(record_windows, stride=stride)
    if contig.shape[1] < 2:
        raise ValueError(f"Expected >= 2 channels, got {contig.shape[1]}")
    n_needed = int(np.ceil(16.0 * fs / float(speed_hz)))
    if len(contig) < n_needed:
        raise ValueError(f"Stitched signal length {len(contig)} < {n_needed} needed for 16 rev")
    n_segs = min(max_segments, max(1, (len(contig) - n_needed) // (n_needed // 2) + 1))
    starts = np.unique(np.linspace(0, len(contig) - n_needed, n_segs, dtype=int))
    rows = []
    for st in starts:
        seg = contig[st : st + n_needed]
        f0 = physical_features_nrev(seg[:, 0], float(speed_hz), fs=fs, revolutions=16)
        f1 = physical_features_nrev(seg[:, 1], float(speed_hz), fs=fs, revolutions=16)
        rows.append(_features_dict_to_row(f0, f1))
    return np.stack(rows, axis=0)


def extract_16rev_from_mat(
    mat_path: Path | str,
    speed_hz: float,
    fs: int = SAMPLE_RATE,
    segments: int = 24,
) -> np.ndarray:
    """Extract [K, 60] raw 16-rev features directly from an original .MAT recording."""
    mat = loadmat(str(mat_path), variable_names=["Data", "SampleRate"])
    raw = np.asarray(mat["Data"], dtype=np.float64)
    mat_fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
    if raw.ndim != 2 or raw.shape[1] < 2 or mat_fs != fs:
        raise ValueError(f"Unexpected MAT recording {mat_path}: shape={raw.shape}, fs={mat_fs}")
    n_needed = int(np.ceil(16.0 * fs / float(speed_hz)))
    starts = np.unique(np.linspace(0, max(0, len(raw) - n_needed), segments, dtype=int))
    rows = []
    for st in starts:
        seg = raw[st : st + n_needed]
        f0 = physical_features_nrev(seg[:, 0], float(speed_hz), fs=fs, revolutions=16)
        f1 = physical_features_nrev(seg[:, 1], float(speed_hz), fs=fs, revolutions=16)
        rows.append(_features_dict_to_row(f0, f1))
    return np.stack(rows, axis=0)

"""Standalone raw signal loader, validator, 4096/2048 windower, and 8-rev/16-rev physics extractor.

Operates on raw vibration recordings WITHOUT ground-truth labels, split names, or cached files.
Reproduces full_data_study/extract_fulldata.py and 026/reassess_16rev.py bit-for-bit.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, hilbert, sosfiltfilt

BANDS = ((400, 1300), (1300, 3700), (3700, 6300))
FAULT_ORDER = 3.125
CARRIER_ORDER = 0.21875
HARMONICS = (1, 2, 3, 4)
POINTS_PER_REV = 256
WINDOW_LENGTH = 4096
WINDOW_STRIDE = 2048

RAW_KEYS_30 = (
    "rms", "crest", "kurtosis",
    "band1_envelope_rms", "band1_fault_h1", "band1_fault_h2", "band1_fault_h3", "band1_fault_h4",
    "band1_side_h1", "band1_side_h2", "band1_side_h3", "band1_side_h4",
    "band2_envelope_rms", "band2_fault_h1", "band2_fault_h2", "band2_fault_h3", "band2_fault_h4",
    "band2_side_h1", "band2_side_h2", "band2_side_h3", "band2_side_h4",
    "band3_envelope_rms", "band3_fault_h1", "band3_fault_h2", "band3_fault_h3", "band3_fault_h4",
    "band3_side_h1", "band3_side_h2", "band3_side_h3", "band3_side_h4",
)
PCOLS_60 = tuple([f"ch0_{k}" for k in RAW_KEYS_30] + [f"ch1_{k}" for k in RAW_KEYS_30])


def load_raw_signal_and_metadata(
    source: str | Path | np.ndarray,
    sample_rate: int | None = None,
    speed_hz: float | None = None,
    channel_map: tuple[int, int] | list[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load raw signal [T, C] and validate required metadata cleanly."""
    if isinstance(source, np.ndarray):
        arr = np.asarray(source)
        src_name = "<in-memory-ndarray>"
        inferred_fs = sample_rate
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Recording not found: {path}")
        src_name = path.name
        suf = path.suffix.lower()
        inferred_fs = sample_rate
        if suf == ".mat":
            try:
                mat = loadmat(str(path), variable_names=["Data", "SampleRate"])
                if "Data" not in mat:
                    raise KeyError("Data variable not in MAT")
                arr = np.asarray(mat["Data"])
                if inferred_fs is None and "SampleRate" in mat:
                    inferred_fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
            except NotImplementedError:
                import h5py
                with h5py.File(str(path), "r") as hf:
                    key = "Data" if "Data" in hf else max(hf.keys(), key=lambda k: hf[k].size)
                    arr = np.asarray(hf[key])
                    if inferred_fs is None and "SampleRate" in hf:
                        inferred_fs = int(np.asarray(hf["SampleRate"]).reshape(-1)[0])
        elif suf == ".npy":
            arr = np.load(path, allow_pickle=False)
        elif suf == ".npz":
            with np.load(path, allow_pickle=False) as z:
                key = "signal" if "signal" in z else list(z.keys())[0]
                arr = z[key]
                if inferred_fs is None and "sample_rate" in z:
                    inferred_fs = int(np.asarray(z["sample_rate"]).reshape(-1)[0])
        elif suf in (".csv", ".txt"):
            arr = np.loadtxt(path, delimiter="," if suf == ".csv" else None)
        else:
            raise ValueError(f"Unsupported signal file format: {suf}")

    arr = np.squeeze(np.asarray(arr))
    if arr.ndim == 1:
        raise ValueError(f"At least 2 vibration channels are required (got 1D shape={arr.shape})")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [T, C] or [C, T], got shape={arr.shape}")
    # Orient to [T, C] (time longer than channels)
    if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 16:
        arr = arr.T
    if arr.shape[1] < 2:
        raise ValueError(f"At least 2 channels required for ch0+ch1 physics features, got C={arr.shape[1]}")

    if channel_map is not None:
        if len(channel_map) != 2:
            raise ValueError(f"channel_map must specify 2 channel indices [ch0, ch1], got {channel_map}")
        if max(channel_map) >= arr.shape[1] or min(channel_map) < 0:
            raise IndexError(f"channel_map {channel_map} out of bounds for C={arr.shape[1]}")
        arr = arr[:, list(channel_map)]
    else:
        arr = arr[:, :2]

    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Input vibration signal contains NaN or Inf values")

    if inferred_fs is None or int(inferred_fs) <= 2 * BANDS[-1][1]:
        raise ValueError(f"Valid sample_rate > {2 * BANDS[-1][1]} Hz required (got {inferred_fs})")
    fs = int(inferred_fs)

    if speed_hz is None or not np.isfinite(speed_hz) or float(speed_hz) <= 0.0:
        raise ValueError(f"Valid positive rotational speed_hz is required (got {speed_hz}); raw tachometer extraction is unsupported")
    spd = float(speed_hz)

    min_len = max(WINDOW_LENGTH, int(np.ceil(8.0 * fs / spd)))
    if len(arr) < min_len:
        raise ValueError(f"Signal too short: {len(arr)} samples < {min_len} required for 4096 window & 8 revolutions at {spd} Hz")

    meta = {
        "source": src_name,
        "sample_rate_hz": fs,
        "rotational_speed_hz": spd,
        "n_samples": int(len(arr)),
        "duration_sec": round(float(len(arr)) / float(fs), 3),
        "n_channels_used": 2,
        "tachometer_signal": None,
        "kinematics_wt_planetary": {
            "fault_order": FAULT_ORDER,
            "carrier_order": CARRIER_ORDER,
            "bands_hz": [list(b) for b in BANDS],
        },
    }
    return arr, meta


def extract_waveform_windows(ch0: np.ndarray, length: int = WINDOW_LENGTH, stride: int = WINDOW_STRIDE) -> tuple[np.ndarray, np.ndarray]:
    """Extract z-normalized [N_win, 1, 4096] windows & start indices matching extract_fulldata.py + mc_gapgmp.py."""
    n = len(ch0)
    n_win = (n - length) // stride + 1
    if n_win < 1:
        raise ValueError(f"Cannot extract any {length}-sample window from length {n}")
    starts = np.arange(n_win, dtype=np.int64) * stride
    win = np.empty((n_win, length), dtype=np.float32)
    for i, st in enumerate(starts):
        seg = ch0[int(st) : int(st) + length]
        win[i] = (seg - seg.mean()) / (seg.std() + 1e-8)
    return win[:, None, :], starts


def compute_physics_single_channel_nrev(
    x: np.ndarray,
    speed: float,
    fs: int,
    revolutions: int = 8,
) -> dict[str, float]:
    """Angle-domain envelope-order extractor identical to 012/physical.py (8-rev) & 026/reassess_16rev.py (16-rev)."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    n_needed = int(np.ceil(revolutions * fs / speed))
    if len(x) < n_needed:
        raise ValueError(f"Need {n_needed} samples for {revolutions} rev at {speed} Hz, got {len(x)}")
    x = x[:n_needed]
    time = np.arange(len(x)) / fs
    angle_time = np.arange(revolutions * POINTS_PER_REV) / (POINTS_PER_REV * speed)
    orders = np.fft.rfftfreq(len(angle_time), d=1.0 / POINTS_PER_REV)
    bin_hw = 1.0 / float(revolutions)  # 0.125X for 8 rev, 0.0625X for 16 rev

    rms = float(np.sqrt(np.mean(x * x)))
    res = {
        "rms": rms,
        "crest": float(np.max(np.abs(x)) / max(rms, 1e-12)),
        "kurtosis": float(np.mean(x**4) / max(rms**4, 1e-12)),
    }
    for b_idx, band in enumerate(BANDS, 1):
        sos = butter(4, band, fs=fs, btype="bandpass", output="sos")
        filtered = sosfiltfilt(sos, x)
        envelope = np.abs(hilbert(filtered))
        aligned = np.interp(angle_time, time, envelope)
        aligned -= aligned.mean()
        spectrum = np.abs(np.fft.rfft(aligned * np.hanning(len(aligned))))
        floor = float(np.sqrt(np.mean(spectrum[(orders >= 0.5) & (orders <= 20)] ** 2))) + 1e-12
        res[f"band{b_idx}_envelope_rms"] = float(np.sqrt(np.mean(aligned**2)))
        for h in HARMONICS:
            target = FAULT_ORDER * h
            center = np.abs(orders - target) <= bin_hw
            side = (np.abs(orders - (target - CARRIER_ORDER)) <= bin_hw) | (
                np.abs(orders - (target + CARRIER_ORDER)) <= bin_hw
            )
            res[f"band{b_idx}_fault_h{h}"] = float(np.max(spectrum[center]) / floor)
            res[f"band{b_idx}_side_h{h}"] = float(np.mean(spectrum[side]) / floor)
    return res


def _phys_batch_worker(args: tuple[np.ndarray, np.ndarray, float, int, int]) -> np.ndarray:
    """Process a chunk of [st_indices] contiguous slices into [K, 60] float32 features."""
    raw_2ch, c_starts, speed, fs, rev = args
    n_needed = int(np.ceil(rev * fs / speed))
    out = np.empty((len(c_starts), 60), dtype=np.float32)
    for idx, cs in enumerate(c_starts):
        seg = raw_2ch[int(cs) : int(cs) + n_needed]
        f0 = compute_physics_single_channel_nrev(seg[:, 0], speed, fs, rev)
        f1 = compute_physics_single_channel_nrev(seg[:, 1], speed, fs, rev)
        out[idx] = np.asarray([f0[k] for k in RAW_KEYS_30] + [f1[k] for k in RAW_KEYS_30], dtype=np.float32)
    return out


def extract_centered_8rev_physics(
    raw_2ch: np.ndarray,
    starts: np.ndarray,
    speed: float,
    fs: int,
    max_workers: int = 8,
    progress_cb: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Extract centered 8-rev [N_win, 60] physics features with optional parallel workers & progress updates."""
    n_tot = len(raw_2ch)
    n_win = len(starts)
    clen = int(np.ceil(8.0 * fs / speed))
    c_starts = np.clip(starts + WINDOW_LENGTH // 2 - clen // 2, 0, n_tot - clen).astype(np.int64)

    if max_workers <= 1 or n_win < 256:
        out = _phys_batch_worker((raw_2ch, c_starts, speed, fs, 8))
        if progress_cb:
            progress_cb(n_win, n_win)
        return out

    # Split into chunks using minimal contiguous array slices to avoid pickling full recording N times on Windows
    chunk_size = max(128, int(np.ceil(n_win / max(max_workers * 2, 1))))
    chunks = [c_starts[i : i + chunk_size] for i in range(0, n_win, chunk_size)]
    results = [None] * len(chunks)
    done = 0
    with ProcessPoolExecutor(max_workers=min(max_workers, 6)) as pool:
        from concurrent.futures import as_completed
        futs = {}
        for idx, ch in enumerate(chunks):
            c_min = int(ch.min())
            c_max = int(ch.max())
            sub_arr = np.ascontiguousarray(raw_2ch[c_min : c_max + clen])
            futs[pool.submit(_phys_batch_worker, (sub_arr, ch - c_min, speed, fs, 8))] = idx
        for fut in as_completed(futs):
            idx = futs[fut]
            results[idx] = fut.result()
            done += len(chunks[idx])
            if progress_cb:
                progress_cb(done, n_win)
    return np.concatenate(results, axis=0)


def extract_16rev_reassess_physics(
    raw_2ch: np.ndarray,
    speed: float,
    fs: int,
    segments: int = 24,
) -> np.ndarray:
    """Extract K=24 evenly spaced 16-rev [K, 60] physics features from contiguous [T, 2]."""
    n_needed = int(np.ceil(16.0 * fs / speed))
    if len(raw_2ch) < n_needed:
        raise ValueError(f"Need {n_needed} samples for 16-rev reassessment at {speed} Hz, got {len(raw_2ch)}")
    starts = np.unique(np.linspace(0, len(raw_2ch) - n_needed, segments, dtype=int))
    return _phys_batch_worker((raw_2ch, starts, speed, fs, 16))

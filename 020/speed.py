"""Label-free speed reference audit; a valid flag is required before order fusion."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch


def estimate_speed(reference: np.ndarray, fs: int, nominal: float) -> dict:
    x = np.asarray(reference, dtype=np.float64).reshape(-1)
    if fs <= 0 or nominal <= 0 or len(x) < fs * 2 or not np.isfinite(x).all():
        raise ValueError("invalid speed reference")
    x = x - np.mean(x)
    if np.std(x) < 1e-10:
        return {"valid": False, "median_hz": float("nan"), "rel_err": float("nan"),
                "std_rel": float("nan"), "snr_db": float("-inf")}
    # Downsample well below the raw 48 kHz rate after low-pass filtering.
    step = max(1, int(fs / max(20 * nominal, 500)))
    if step > 1:
        anti = butter(4, .4 * fs / step, fs=fs, output="sos")
        x = sosfiltfilt(anti, x)[::step]
    rate = fs / step
    band = butter(4, [.6 * nominal, 1.4 * nominal], fs=rate, btype="bandpass", output="sos")
    carrier = sosfiltfilt(band, x)
    phase = np.unwrap(np.angle(hilbert(carrier)))
    frequency = np.diff(phase) * rate / (2 * np.pi)
    # Remove filter edge effects and summarize one-second medians.
    trim = int(rate)
    frequency = frequency[trim:-trim] if len(frequency) > 3 * trim else frequency
    blocks = [np.median(b) for b in np.array_split(frequency, max(1, int(len(frequency) / rate)))]
    blocks = np.asarray(blocks)
    med = float(np.median(blocks))
    std_rel = float(np.std(blocks) / max(med, 1e-12))
    f, power = welch(x, fs=rate, nperseg=min(len(x), int(rate * 4)))
    peak = np.max(power[np.abs(f - nominal) < max(2, .1 * nominal)])
    floor = np.median(power[(f > .5 * nominal) & (f < 1.5 * nominal)]) + 1e-20
    snr = float(10 * np.log10(max(peak, 1e-20) / floor))
    rel = abs(med - nominal) / nominal
    valid = bool(rel < .01 and std_rel < .01 and snr > 10)
    return {"valid": valid, "median_hz": med, "rel_err": float(rel),
            "std_rel": std_rel, "snr_db": snr}

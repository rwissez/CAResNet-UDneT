"""WT-Planetary physics audit: band-limited envelope orders on eight revolutions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, hilbert

ROOT = Path(__file__).resolve().parents[1]
BANDS = ((400, 1300), (1300, 3700), (3700, 6300))
FAULT_ORDER = 3.125
CARRIER_ORDER = 0.21875
HARMONICS = (1, 2, 3, 4)
REVOLUTIONS = 8
POINTS_PER_REV = 256
SAMPLE_RATE = 48000


def physical_features(x: np.ndarray, speed: float, fs: int = SAMPLE_RATE,
                      fault_order: float = FAULT_ORDER,
                      carrier_order: float = CARRIER_ORDER) -> dict[str, float]:
    """Compute pre-specified order energies; nominal speed assumes near-stationarity."""
    if (x.ndim != 1 or not np.isfinite(x).all() or speed <= 0 or
            fs <= 2 * BANDS[-1][1] or fault_order <= 0 or carrier_order <= 0 or
            fault_order * max(HARMONICS) + carrier_order > 20):
        raise ValueError("invalid waveform, speed, or sample rate")
    x = x.astype(np.float64) - np.mean(x)
    n_needed = int(np.ceil(REVOLUTIONS * fs / speed))
    if len(x) < n_needed:
        raise ValueError(f"need {n_needed} samples for eight revolutions at {speed} Hz")
    x = x[:n_needed]
    time = np.arange(len(x)) / fs
    angle_time = np.arange(REVOLUTIONS * POINTS_PER_REV) / (POINTS_PER_REV * speed)
    orders = np.fft.rfftfreq(len(angle_time), d=1 / POINTS_PER_REV)
    result = {"rms": float(np.sqrt(np.mean(x*x))),
              "crest": float(np.max(np.abs(x)) / max(np.sqrt(np.mean(x*x)), 1e-12)),
              "kurtosis": float(np.mean(x**4) / max(np.mean(x*x)**2, 1e-12))}
    for band_index, band in enumerate(BANDS, 1):
        sos = butter(4, band, fs=fs, btype="bandpass", output="sos")
        filtered = sosfiltfilt(sos, x)
        envelope = np.abs(hilbert(filtered))
        aligned = np.interp(angle_time, time, envelope)
        aligned -= aligned.mean()
        spectrum = np.abs(np.fft.rfft(aligned * np.hanning(len(aligned))))
        # Local spectral floor; every target uses the same predeclared window.
        floor = float(np.sqrt(np.mean(spectrum[(orders >= .5) & (orders <= 20)]**2))) + 1e-12
        result[f"band{band_index}_envelope_rms"] = float(np.sqrt(np.mean(aligned**2)))
        for harmonic in HARMONICS:
            target = fault_order * harmonic
            center = np.abs(orders-target) <= .125
            side = ((np.abs(orders-(target-carrier_order)) <= .125) |
                    (np.abs(orders-(target+carrier_order)) <= .125))
            result[f"band{band_index}_fault_h{harmonic}"] = float(np.max(spectrum[center]) / floor)
            result[f"band{band_index}_side_h{harmonic}"] = float(np.mean(spectrum[side]) / floor)
    return result


def audit(root: Path, output: Path, segments: int = 24) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if segments < 2:
        raise ValueError("need at least two excerpts per file")
    files = sorted(root.glob("*/*/*.MAT"))
    if len(files) != 25:
        raise ValueError(f"expected 25 original files, got {len(files)}")
    windows, summaries = [], []
    for path in files:
        mat = loadmat(path, variable_names=["Data", "SampleRate"])
        data = np.asarray(mat["Data"])
        fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
        speed = float(path.stem.split("_")[-1])
        length = int(np.ceil(REVOLUTIONS * fs / speed))
        if data.ndim != 2 or data.shape[1] < 2 or fs != SAMPLE_RATE or len(data) < length:
            raise ValueError(f"unexpected recording: {path}")
        starts = np.linspace(0, len(data)-length, segments, dtype=int)
        split = "train" if path.parent.name == "1" and speed in (20,25) else (
                "calib" if path.parent.name == "1" and speed == 30 else (
                "test" if path.parent.name == "1" else "test_ood"))
        for channel in (0, 1):
            for index, start in enumerate(starts):
                values = physical_features(data[start:start+length, channel], speed, fs)
                windows.append({"file":path.name,"class":path.parent.parent.name,
                                "condition":int(path.parent.name),"speed":speed,"split":split,
                                "channel":channel,"excerpt":index,"start":int(start),**values})
        print(f"processed {path.name}", flush=True)
    frame = pd.DataFrame(windows)
    frame.to_csv(output / "windows.csv", index=False)
    numeric = [c for c in frame.columns if c.startswith("band") or c in ("rms","crest","kurtosis")]
    summary = frame.groupby(["split","file","class","condition","speed","channel"],as_index=False)[numeric].median()
    summary.to_csv(output / "files.csv", index=False)
    # Audit only: report held-out values, never fit boundaries to held-out labels.
    for channel in (0,1):
        selected = summary[summary.channel == channel]
        for split in ("train","calib","test","test_ood"):
            group = selected[selected.split == split]
            target = group[group["class"].isin(["missing_tooth","wear"])]
            print(channel, split, target[["class","band1_fault_h1","band2_fault_h1","band3_fault_h1","crest","kurtosis"]].to_string(index=False), flush=True)
    (output / "manifest.json").write_text(json.dumps({"sample_rate":SAMPLE_RATE,"gear_teeth":{"sun":28,"planet":36,"planet_count":4,"ring":100},
      "fault_order":FAULT_ORDER,"carrier_order":CARRIER_ORDER,"bands_hz":BANDS,"revolutions":REVOLUTIONS,
      "points_per_revolution":POINTS_PER_REV,"order_resolution":1/REVOLUTIONS,"segments_per_file":segments,
      "source":"https://www.mdpi.com/2078-2489/17/10/938","boundary_fit":"none; descriptive audit only"},indent=2),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT/"data"/"wt_planetary")
    p.add_argument("--output",type=Path,default=ROOT/"012"/"outputs"/"audit")
    p.add_argument("--segments",type=int,default=24)
    a=p.parse_args()
    audit(a.root,a.output,a.segments)

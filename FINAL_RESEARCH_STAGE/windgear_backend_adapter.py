"""Production Research Backend Adapter (`FINAL_RESEARCH_STAGE/`).

Wraps frozen `WindGearDiagnosticEngineV2` (`phase4_targeted_repair/model_bundle_v2/`)
without modifying any Phase 4 or historical files. Adds verified `signal_quality`
and standalone `branch_comparison` telemetry using the actual raw signal and
exported `physics_v2.npz` / `calibration_v2.json` parameters (zero retraining).
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import expit

STAGE_DIR = Path(__file__).resolve().parent
ROOT = STAGE_DIR.parent
P4_DIR = ROOT / "phase4_targeted_repair"
P3_DIR = ROOT / "phase3_unified_diagnosis"
for p in (str(ROOT), str(P4_DIR), str(P3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from inference_pkg.preprocessing import extract_centered_8rev_physics, extract_waveform_windows, load_raw_signal_and_metadata  # noqa: E402
from inference_pkg.schema import CLASS_ORDER  # noqa: E402
from inference_v2 import MODEL_VERSION_V2, WindGearDiagnosticEngineV2, _node_design_matrix_v2  # noqa: E402

ADAPTER_VERSION = "2.1.0"


def compute_signal_quality(raw_2ch: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
    """Compute physical signal-quality indicators directly from raw vibration channels."""
    arr = np.asarray(raw_2ch, dtype=np.float64)
    n_samp, n_ch = arr.shape
    nan_inf = int(np.isnan(arr).sum() + np.isinf(arr).sum())
    per_ch = {}
    zero_var = False
    for ch in range(min(n_ch, 2)):
        sig = arr[:, ch]
        rms = float(np.sqrt(np.mean(sig ** 2))) if n_samp > 0 else 0.0
        peak = float(np.max(np.abs(sig))) if n_samp > 0 else 0.0
        std = float(np.std(sig)) if n_samp > 0 else 0.0
        crest = float(peak / max(rms, 1e-12))
        max_abs = max(peak, 1e-12)
        clip_ratio = float(np.mean(np.abs(sig) >= 0.999 * max_abs)) if peak > 0.0 else 1.0
        if std < 1e-9:
            zero_var = True
        per_ch[f"ch{ch}"] = {
            "rms": round(rms, 6),
            "peak": round(peak, 6),
            "std": round(std, 6),
            "crest_factor": round(crest, 4),
            "near_peak_ratio": round(clip_ratio, 6),
        }
    return {
        "n_samples": int(n_samp),
        "sample_rate_hz": int(meta["sample_rate_hz"]),
        "duration_sec": float(meta["duration_sec"]),
        "nan_inf_count": nan_inf,
        "zero_variance_flag": bool(zero_var),
        "channels": per_ch,
    }


class WindGearBackendAdapter:
    """Stable backend adapter exposing `WindGearDiagnosticEngineV2` + `signal_quality` + `branch_comparison`."""

    def __init__(self, bundle_dir: str | Path | None = None, device: str = "auto") -> None:
        self.bundle_dir = (P4_DIR / "model_bundle_v2" if bundle_dir is None else Path(bundle_dir)).resolve()
        self.engine = WindGearDiagnosticEngineV2(bundle_dir=self.bundle_dir, device=device)

    def _run_with_extras(
        self,
        raw_2ch: np.ndarray,
        meta: dict[str, Any],
        recording_id: str,
        m_samples: int = 128,
        seed: int = 0,
        max_workers: int = 8,
        progress_cb: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        sig_qual = compute_signal_quality(raw_2ch, meta)
        if sig_qual["nan_inf_count"] > 0:
            raise ValueError(f"Input vibration signal contains {sig_qual['nan_inf_count']} NaN/Inf values.")
        if sig_qual["zero_variance_flag"]:
            raise ValueError("Input vibration signal has near-zero variance (flat channel).")

        speed_hz = float(meta["rotational_speed_hz"])
        fs = int(meta["sample_rate_hz"])

        windows, win_starts = extract_waveform_windows(raw_2ch[:, 0])
        phys8 = extract_centered_8rev_physics(raw_2ch, win_starts, speed_hz, fs, max_workers=max_workers)

        # Standalone core v2 engine run reusing verified precomputed_phys8 so 8-rev features are extracted once
        report = self.engine._run_core(
            raw_2ch,
            meta,
            recording_id=recording_id,
            m_samples=m_samples,
            seed=seed,
            max_workers=max_workers,
            precomputed_phys8=phys8,
            progress_cb=progress_cb,
        )
        out = report.to_dict()

        # Standalone Waveform-only (W5 + G2 head) & Physics-only node probabilities for side-by-side UI comparison
        wf = self.engine._run_waveform_and_locked_mc(windows, m_samples=4, seed=seed)
        w5_mean = np.clip(wf["w5_probs"].mean(axis=0), 1e-12, 1.0)
        w5_mean /= w5_mean.sum()

        cal8 = self.engine.cal_cfg["node_wise_no_bias_8rev"]
        zc_det = (_node_design_matrix_v2(phys8, speed_hz, self.engine.phys8["c"]) @ self.engine.phys8["c"]["theta"]) / cal8["T_coarse"]
        zm_det = (_node_design_matrix_v2(phys8, speed_hz, self.engine.phys8["m"]) @ self.engine.phys8["m"]["theta"]) / cal8["T_miss"]
        zw_det = (_node_design_matrix_v2(phys8, speed_hz, self.engine.phys8["w"]) @ self.engine.phys8["w"]["theta"]) / cal8["T_wb"]

        g1_p = np.clip(expit(zc_det), 1e-12, 1.0 - 1e-12)
        qm_p = np.clip(expit(zm_det), 1e-12, 1.0 - 1e-12)
        qw_p = np.clip(expit(zw_det), 1e-12, 1.0 - 1e-12)
        q2_w = np.clip(expit(wf["dz_det"] / cal8["T_g2"]), 1e-12, 1.0 - 1e-12)

        phys_g1_sub = np.stack(
            [
                g1_p * (1.0 - qm_p) * (1.0 - qw_p),
                g1_p * qm_p,
                g1_p * (1.0 - qm_p) * qw_p,
            ],
            axis=1,
        ).mean(axis=0)

        out["adapter_version"] = ADAPTER_VERSION
        out["model_version"] = MODEL_VERSION_V2
        out["signal_quality"] = sig_qual
        out["branch_comparison"] = {
            "w5_record_probabilities": {CLASS_ORDER[i]: round(float(w5_mean[i]), 6) for i in range(5)},
            "w5_predicted_class": CLASS_ORDER[int(np.argmax(w5_mean))],
            "g2_waveform_root_crack_given_g2_prob": round(float(q2_w.mean()), 6),
            "physics_node_g1_coarse_prob": round(float(g1_p.mean()), 6),
            "physics_node_missing_given_g1_prob": round(float(qm_p.mean()), 6),
            "physics_node_wear_given_wb_prob": round(float(qw_p.mean()), 6),
            "physics_g1_sub_probabilities": {
                "broken": round(float(phys_g1_sub[0]), 6),
                "missing_tooth": round(float(phys_g1_sub[1]), 6),
                "wear": round(float(phys_g1_sub[2]), 6),
            },
        }
        return out

    def diagnose_file(
        self,
        file_path: str | Path,
        speed_hz: float,
        sample_rate: int | None = None,
        channel_map: tuple[int, int] | list[int] | None = None,
        m_samples: int = 128,
        seed: int = 0,
        max_workers: int = 8,
        progress_cb: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        raw_2ch, meta = load_raw_signal_and_metadata(
            file_path, sample_rate=sample_rate, speed_hz=speed_hz, channel_map=channel_map
        )
        return self._run_with_extras(
            raw_2ch, meta, Path(file_path).name, m_samples=m_samples, seed=seed, max_workers=max_workers, progress_cb=progress_cb
        )

    def diagnose_array(
        self,
        signal_2ch: np.ndarray,
        sample_rate: int,
        speed_hz: float,
        recording_id: str = "in_memory_record",
        m_samples: int = 128,
        seed: int = 0,
        max_workers: int = 4,
        progress_cb: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        raw_2ch, meta = load_raw_signal_and_metadata(signal_2ch, sample_rate=sample_rate, speed_hz=speed_hz)
        return self._run_with_extras(
            raw_2ch, meta, recording_id, m_samples=m_samples, seed=seed, max_workers=max_workers, progress_cb=progress_cb
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="WindGear Research Backend Adapter (v2.0.0)")
    parser.add_argument("--input", required=True, help="Path to raw vibration file (.mat/.npy/.npz/.csv)")
    parser.add_argument("--speed-hz", required=True, type=float, help="Rotational speed in Hz (>0)")
    parser.add_argument("--sample-rate", type=int, default=None, help="Sampling rate in Hz (auto-read from .MAT when present)")
    parser.add_argument("--bundle-dir", default=str(P4_DIR / "model_bundle_v2"), help="Path to model_bundle_v2")
    parser.add_argument("--m-samples", type=int, default=128, help="Even Monte Carlo + parameter draws")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output-json", default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    adapter = WindGearBackendAdapter(args.bundle_dir)
    rep = adapter.diagnose_file(args.input, speed_hz=args.speed_hz, sample_rate=args.sample_rate, m_samples=args.m_samples, seed=args.seed)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    summary = {
        k: rep[k]
        for k in (
            "schema_version",
            "model_version",
            "adapter_version",
            "predicted_class",
            "agent_action",
            "record_probabilities",
            "signal_quality",
            "branch_comparison",
            "warnings",
            "processing_time",
        )
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

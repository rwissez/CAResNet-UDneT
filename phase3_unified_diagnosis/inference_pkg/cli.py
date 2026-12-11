"""CLI entry point for standalone WindGear Phase 3 diagnosis."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

P3_DIR = Path(__file__).resolve().parents[1]
if str(P3_DIR.parent) not in sys.path:
    sys.path.insert(0, str(P3_DIR.parent))

from phase3_unified_diagnosis.inference_pkg.engine import WindGearDiagnosticEngine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="WindGear Phase 3 Standalone Fault & Uncertainty Diagnosis")
    ap.add_argument("--input", required=True, type=Path, help="Path to raw vibration recording (.mat/.npy/.npz/.csv)")
    ap.add_argument("--speed-hz", required=True, type=float, help="Shaft rotational speed in Hz (e.g. 25.0)")
    ap.add_argument("--sample-rate", type=int, default=None, help="Sampling rate in Hz (auto-read from .MAT SampleRate if omitted)")
    ap.add_argument("--bundle", type=Path, default=P3_DIR / "model_bundle", help="Path to exported frozen model_bundle/")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--m-samples", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save full JSON report")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    def _cb(ev: dict) -> None:
        if not args.quiet:
            print(f"[event] {json.dumps(ev)}", flush=True)

    engine = WindGearDiagnosticEngine(args.bundle, device=args.device)
    rep = engine.diagnose_file(
        args.input, speed_hz=args.speed_hz, sample_rate=args.sample_rate,
        m_samples=args.m_samples, seed=args.seed, max_workers=args.workers, progress_cb=_cb,
    )
    d = rep.to_dict()
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(d, indent=2), encoding="utf-8")

    summary = {k: v for k, v in d.items() if k != "window_predictions"}
    summary["window_summary"] = {"n_windows": d["window_predictions"]["n_windows"]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

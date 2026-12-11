"""Verify Phase 4 cached 40-55 Hz waveform, 8-rev physics, and 16-rev physics alignment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

P4_DIR = Path(__file__).resolve().parent
ROOT = P4_DIR.parent
P3_DIR = ROOT / "phase3_unified_diagnosis"


def verify_cache() -> dict:
    cache_dir = P4_DIR / "cache"
    out_dir = P4_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = cache_dir / "holdout_40_55_bundle.npz"
    meta_path = cache_dir / "holdout_40_55_meta.csv"
    meta16_path = cache_dir / "holdout_40_55_phys16_meta.csv"
    manifest_path = P3_DIR / "outputs/holdout_manifest.json"
    p3_per_file = P3_DIR / "cache/holdout_per_file"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_info = manifest["files"]

    df_meta = pd.read_csv(meta_path)
    df_meta16 = pd.read_csv(meta16_path)
    z = np.load(npz_path, allow_pickle=False)

    phys8 = z["phys8"]
    pooled = z["pooled_gapgmp"]
    w5 = z["w5_probs"]
    dz_g2 = z["dz_g2_det"]
    phys16 = z["phys16"]

    n_w = len(df_meta)
    n_16 = len(df_meta16)
    assert n_w == 285464, f"Expected 285464 windows, got {n_w}"
    assert phys8.shape == (n_w, 60), f"phys8 shape mismatch: {phys8.shape}"
    assert pooled.shape == (n_w, 384), f"pooled shape mismatch: {pooled.shape}"
    assert w5.shape == (n_w, 5), f"w5 shape mismatch: {w5.shape}"
    assert dz_g2.shape == (n_w,), f"dz_g2 shape mismatch: {dz_g2.shape}"
    assert n_16 == 960, f"Expected 960 16-rev rows, got {n_16}"
    assert phys16.shape == (n_16, 60), f"phys16 shape mismatch: {phys16.shape}"

    nan_inf = {
        k: int(np.isnan(z[k]).sum() + np.isinf(z[k]).sum())
        for k in ("phys8", "pooled_gapgmp", "w5_probs", "dz_g2_det", "phys16")
    }
    assert all(v == 0 for v in nan_inf.values()), f"NaN/Inf detected: {nan_inf}"

    w5_sum_err = float(np.max(np.abs(w5.astype(np.float64).sum(axis=1) - 1.0)))
    assert w5_sum_err < 1e-5, f"w5_probs sum error too large: {w5_sum_err}"
    assert float(w5.min()) >= 0.0 and float(w5.max()) <= 1.0

    # Verify exact per-file alignment against Phase 3 holdout_per_file/*.npz and manifest
    uniq_files = df_meta["file"].unique().tolist()
    assert len(uniq_files) == 40
    assert set(uniq_files) == {e["file"] for e in files_info}

    max_phys8_diff = 0.0
    offset = 0
    per_file_checks = []
    for e in files_info:
        fn = e["file"]
        p3_npz = np.load(p3_per_file / f"{fn[:-4]}.npz", allow_pickle=False)
        p3_phys8 = p3_npz["phys8"].astype(np.float32)
        nf = len(p3_phys8)

        sub_meta = df_meta.iloc[offset : offset + nf]
        assert (sub_meta["file"] == fn).all(), f"File ordering mismatch at offset {offset} for {fn}"
        assert (sub_meta["condition"] == int(e["condition"])).all()
        assert np.allclose(sub_meta["speed"].to_numpy(), float(e["speed_hz"]))

        diff = float(np.max(np.abs(phys8[offset : offset + nf] - p3_phys8)))
        max_phys8_diff = max(max_phys8_diff, diff)
        assert diff == 0.0, f"phys8 mismatch for {fn}: {diff}"

        n16_f = int((df_meta16["file"] == fn).sum())
        assert n16_f == 24, f"Expected 24 16-rev segments for {fn}, got {n16_f}"
        per_file_checks.append({"file": fn, "windows": nf, "segments_16rev": n16_f, "phys8_max_abs_diff": diff})
        offset += nf

    assert offset == n_w

    report = {
        "status": "PASS",
        "bundle_path": str(npz_path),
        "n_files": len(uniq_files),
        "n_windows": int(n_w),
        "n_segments_16rev": int(n_16),
        "shapes": {
            "phys8": list(phys8.shape),
            "pooled_gapgmp": list(pooled.shape),
            "w5_probs": list(w5.shape),
            "dz_g2_det": list(dz_g2.shape),
            "phys16": list(phys16.shape),
        },
        "nan_inf_counts": nan_inf,
        "w5_probs_max_simplex_err": w5_sum_err,
        "max_phys8_diff_vs_phase3_cache": max_phys8_diff,
        "per_file_summary": per_file_checks,
    }
    (out_dir / "cache_integrity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[verify_cache_integrity] PASS: {n_w} windows across {len(uniq_files)} files, {n_16} 16-rev segments, max_diff={max_phys8_diff}", flush=True)
    return report


if __name__ == "__main__":
    verify_cache()

"""Canonical full-data extraction for the 40-file WT-Planetary protocol.

Preserves:
- File-level split: 20 train / 5 calib / 5 test / 10 exploratory test_ood
- Waveform geometry: L=4096, stride=2048, ch0 float32 cached per file
- Centered 8-revolution 60-dim physics features (012/physical.py, 021 PCOLS order)
- Deterministic uniformly-spaced scale subsets K in {300, 1000, 2000, 4000, all_valid}
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "012")):
    if p not in sys.path:
        sys.path.insert(0, p)

from physical import REVOLUTIONS, SAMPLE_RATE, physical_features  # noqa: E402
from windgear.data.dataset import scan_recordings  # noqa: E402

NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
CLS_TO_IDX = {c: i for i, c in enumerate(NAMES)}
LENGTH = 4096
STRIDE = 2048


def _load_021_pcols() -> list[str]:
    spec = importlib.util.spec_from_file_location("t021_ext", ROOT / "021/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.PCOLS)


PCOLS = _load_021_pcols()
RAW_KEYS = [c[4:] for c in PCOLS[:30]]  # ch0/ch1 share the exact 30 keys


def _process_one_file(task: tuple[str, str, str, int, float, int, str]) -> dict:
    """Worker: extract signal cache + all valid 4096/2048 windows and centered 60-dim physics."""
    mat_path_s, file_name, split, cond_int, speed, label, sig_dir_s = task
    mat_path = Path(mat_path_s)
    sig_dir = Path(sig_dir_s)
    mat = loadmat(mat_path, variable_names=["Data", "SampleRate"])
    raw = np.asarray(mat["Data"], dtype=np.float32)
    fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
    if raw.ndim != 2 or raw.shape[1] < 2 or fs != SAMPLE_RATE:
        raise ValueError(f"Unexpected .MAT layout in {mat_path}: shape={raw.shape}, fs={fs}")

    # Save raw ch0 float32 signal once for zero-duplication slicing during training
    sig0_path = sig_dir / f"{split}__{file_name[:-4]}.npy"
    np.save(sig0_path, np.ascontiguousarray(raw[:, 0], dtype=np.float32))

    n_total_samples = len(raw)
    n_win = (n_total_samples - LENGTH) // STRIDE + 1
    starts = np.arange(n_win, dtype=np.int64) * STRIDE
    clen = int(np.ceil(REVOLUTIONS * fs / speed))

    phys_mat = np.zeros((n_win, 60), dtype=np.float32)
    c_starts = np.zeros(n_win, dtype=np.int64)

    for i, st in enumerate(starts):
        center = int(st) + LENGTH // 2
        cs = min(max(center - clen // 2, 0), n_total_samples - clen)
        c_starts[i] = cs
        f0 = physical_features(raw[cs : cs + clen, 0], speed, fs)
        f1 = physical_features(raw[cs : cs + clen, 1], speed, fs)
        vec = [f0[k] for k in RAW_KEYS] + [f1[k] for k in RAW_KEYS]
        phys_mat[i] = np.asarray(vec, dtype=np.float32)

    if not np.isfinite(phys_mat).all() or (phys_mat < 0).any():
        raise ValueError(f"Invalid physics feature values in {file_name}")

    return {
        "file": file_name,
        "split": split,
        "class": NAMES[label],
        "condition": int(cond_int),
        "speed": float(speed),
        "y_true": int(label),
        "n_samples": int(n_total_samples),
        "n_win": int(n_win),
        "clen": int(clen),
        "sig0_path": str(sig0_path.relative_to(ROOT)),
        "starts": starts,
        "c_starts": c_starts,
        "phys": phys_mat,
    }


def extract_all(cache_dir: Path, max_workers: int = 16) -> None:
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig_dir = cache_dir / "signals"
    sig_dir.mkdir(parents=True, exist_ok=True)

    recs = scan_recordings(ROOT / "data/wt_split", "presplit", NAMES)
    if len(recs) != 40:
        raise ValueError(f"Expected 40 files in data/wt_split, got {len(recs)}")

    # Sort deterministically by (split, file)
    split_order = {"train": 0, "calib": 1, "test": 2, "test_ood": 3}
    recs = sorted(recs, key=lambda r: (split_order[r.split], r.path.name))

    # Strict file-level partition check
    split_files = {sp: {r.path.name for r in recs if r.split == sp} for sp in split_order}
    assert len(split_files["train"]) == 20 and len(split_files["calib"]) == 5
    assert len(split_files["test"]) == 5 and len(split_files["test_ood"]) == 10
    all_union = set().union(*split_files.values())
    assert len(all_union) == 40, "File overlap across splits!"

    tasks = [
        (str(r.path), r.path.name, r.split, int(r.condition or 1), float(r.speed), CLS_TO_IDX[r.cls], str(sig_dir))
        for r in recs
    ]
    print(f"[extract_fulldata] Processing {len(tasks)} .MAT files across {max_workers} workers...", flush=True)

    results_by_key = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_file, t): t[1] for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            results_by_key[(res["split"], res["file"])] = res
            print(
                f"  done {res['split']:8s}/{res['file']:12s} n_win={res['n_win']} shape={res['phys'].shape}",
                flush=True,
            )

    meta_parts = []
    phys_parts = []
    file_ranges = {}
    offset = 0
    for r in recs:
        res = results_by_key[(r.split, r.path.name)]
        nw = res["n_win"]
        meta_parts.append(
            pd.DataFrame(
                {
                    "global_idx": np.arange(offset, offset + nw, dtype=np.int64),
                    "split": res["split"],
                    "file": res["file"],
                    "class": res["class"],
                    "condition": res["condition"],
                    "speed": res["speed"],
                    "y_true": res["y_true"],
                    "win_ord": np.arange(nw, dtype=np.int64),
                    "window_start": res["starts"],
                    "context_start": res["c_starts"],
                    "context_length": res["clen"],
                    "sig0_path": res["sig0_path"],
                }
            )
        )
        phys_parts.append(res["phys"])
        file_ranges[(res["split"], res["file"])] = (offset, nw)
        offset += nw

    meta_df = pd.concat(meta_parts, ignore_index=True)
    phys_all = np.concatenate(phys_parts, axis=0)
    assert len(meta_df) == len(phys_all) == offset

    meta_df.to_csv(cache_dir / "all_valid_meta.csv", index=False)
    np.save(cache_dir / "all_valid_physics.npy", phys_all)

    # Build deterministic scale indices (300, 1000, 2000, 4000, all_valid) matching make_windows spacing
    scales = {"300": 300, "1000": 1000, "2000": 2000, "4000": 4000, "all_valid": None}
    scale_indices = {}
    scale_counts = {}
    for sname, kmax in scales.items():
        by_split = {sp: [] for sp in split_order}
        for r in recs:
            off, nw = file_ranges[(r.split, r.path.name)]
            if kmax is None or nw <= kmax:
                sel = np.arange(nw, dtype=np.int64)
            else:
                sel = np.unique(np.linspace(0, nw - 1, kmax).round().astype(np.int64))
            by_split[r.split].extend((off + sel).tolist())
        scale_indices[sname] = by_split
        scale_counts[sname] = {sp: len(idxs) for sp, idxs in by_split.items()}

    (cache_dir / "scale_indices.json").write_text(json.dumps(scale_indices), encoding="utf-8")

    # Cross-check 300-window subset against 024/outputs/features_300
    max_diff = 0.0
    checked_files = 0
    for sp in split_order:
        csv_name = "train.csv" if sp == "train" else f"{sp}.csv"
        ref_df = pd.read_csv(ROOT / "024/outputs/features_300" / csv_name)
        idx300 = np.asarray(scale_indices["300"][sp], dtype=np.int64)
        sub_meta = meta_df.iloc[idx300].reset_index(drop=True)
        sub_phys = phys_all[idx300]
        assert len(sub_meta) == len(ref_df), f"300-window length mismatch in {sp}: {len(sub_meta)} vs {len(ref_df)}"
        # Compare aligned by (file, window_start)
        ref_s = ref_df.sort_values(["file", "window_start"]).reset_index(drop=True)
        cur_s = sub_meta.sort_values(["file", "window_start"]).reset_index(drop=True)
        assert (ref_s["file"].to_numpy() == cur_s["file"].to_numpy()).all()
        assert (ref_s["window_start"].to_numpy() == cur_s["window_start"].to_numpy()).all()
        assert (ref_s["y_true"].to_numpy() == cur_s["y_true"].to_numpy()).all()
        # Compare raw physics values via order map
        cur_idx_sorted = cur_s["global_idx"].to_numpy()
        ref_order = np.lexsort((ref_df["window_start"].to_numpy(), ref_df["file"].to_numpy()))
        diff = float(np.max(np.abs(phys_all[cur_idx_sorted] - ref_df.iloc[ref_order][PCOLS].to_numpy(dtype=np.float32))))
        max_diff = max(max_diff, diff)
        checked_files += int(sub_meta["file"].nunique())

    manifest = {
        "total_windows": int(offset),
        "total_files": int(checked_files),
        "pcols": PCOLS,
        "scale_counts": scale_counts,
        "max_abs_diff_vs_024_features_300": max_diff,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[extract_fulldata] DONE in {time.time()-t0:.1f}s! total_windows={offset}, max_diff_vs_024={max_diff:.3e}", flush=True)
    print(json.dumps(scale_counts, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=THIS_DIR / "cache")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    extract_all(a.cache_dir, max_workers=a.workers)

"""Download & SHA-256 verify untouched 40-55 Hz WT-Planetary holdout recordings.

Downloads Condition 2 (40, 45, 50, 55 Hz x 5 classes = 20 files) FIRST,
followed by Condition 1 (40, 45, 50, 55 Hz x 5 classes = 20 files), strictly into
`phase3_unified_diagnosis/data_holdout_40_55/`.
Emits `outputs/holdout_download_manifest.json` after each verified file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from scipy.io import loadmat

P3_DIR = Path(__file__).resolve().parent
MEDIA = "https://media.githubusercontent.com/media/Liudd-BJUT/WT-planetary-gearbox-dataset/master"
RAW = "https://raw.githubusercontent.com/Liudd-BJUT/WT-planetary-gearbox-dataset/master"

CLASS_PREFIX = {
    "healthy": "N",
    "broken": "B",
    "missing_tooth": "M",
    "root_crack": "R",
    "wear": "W",
}
HOLDOUT_SPEEDS = (40, 45, 50, 55)
CHUNK = 8 << 20


def rel_path(cls: str, cond: int, speed: int) -> str:
    return f"{cls}/{cond}/{CLASS_PREFIX[cls]}{cond}_{speed}.MAT"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_pointer(rel: str) -> tuple[int, str]:
    r = requests.get(f"{RAW}/{rel}", timeout=(20, 45))
    r.raise_for_status()
    m_size = re.search(r"size (\d+)", r.text)
    m_oid = re.search(r"oid sha256:([0-9a-f]{64})", r.text)
    if not m_size or not m_oid:
        raise RuntimeError(f"Bad LFS pointer for {rel}: {r.text[:120]}")
    return int(m_size.group(1)), m_oid.group(1)


def fetch_chunk(url: str, start: int, end: int, dest: Path, retries: int = 8) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    for attempt in range(retries):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(15, 30),
            ) as r:
                if r.status_code != 206:
                    raise IOError(f"HTTP {r.status_code}")
                expected = end - start + 1
                with open(tmp, "wb") as f:
                    n = 0
                    for blk in r.iter_content(1 << 20):
                        if blk:
                            f.write(blk)
                            n += len(blk)
                if n != expected:
                    raise IOError(f"Short chunk {n} != {expected}")
            os.replace(tmp, dest)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"    chunk {start}-{end} retry {attempt + 1}/{retries}: {str(exc)[:60]}", flush=True)
            time.sleep(min(2 ** attempt, 15))
    raise IOError(f"Chunk failed permanently: {start}-{end}")


def inspect_mat_integrity(path: Path) -> dict:
    mat = loadmat(str(path), variable_names=["Data", "SampleRate"])
    raw = np.asarray(mat["Data"])
    fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
    finite = bool(np.isfinite(raw).all())
    return {
        "sample_rate": fs,
        "n_samples": int(raw.shape[0]),
        "n_channels": int(raw.shape[1]) if raw.ndim == 2 else 1,
        "duration_sec": round(float(raw.shape[0]) / float(fs), 2),
        "all_finite": finite,
    }


def _save_manifest(manifest_path: Path, entries: list[dict], planned: list[tuple[str, int, int]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "Liudd-BJUT/WT-planetary-gearbox-dataset",
        "holdout_speeds_hz": list(HOLDOUT_SPEEDS),
        "n_planned": len(planned),
        "n_verified": len(entries),
        "files": entries,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=P3_DIR / "data_holdout_40_55")
    ap.add_argument("--manifest", type=Path, default=P3_DIR / "outputs" / "holdout_download_manifest.json")
    ap.add_argument("--conditions", nargs="+", type=int, default=[2, 1])
    ap.add_argument("--speeds", nargs="+", type=int, default=list(HOLDOUT_SPEEDS))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Order: condition list in order (Condition 2 first -> Condition 1 second), then speed, then class
    planned: list[tuple[str, int, int]] = [
        (cls, cond, spd)
        for cond in args.conditions
        for spd in args.speeds
        for cls in CLASS_PREFIX
    ]

    entries: list[dict] = []
    if args.manifest.exists():
        try:
            old = json.loads(args.manifest.read_text(encoding="utf-8"))
            by_rel = {e["rel_path"]: e for e in old.get("files", [])}
        except Exception:
            by_rel = {}
    else:
        by_rel = {}

    print(f"[download_holdout] Planned {len(planned)} files -> {out}", flush=True)
    for i, (cls, cond, spd) in enumerate(planned, 1):
        rel = rel_path(cls, cond, spd)
        dest = out / rel
        size, oid = fetch_pointer(rel)
        if dest.exists() and dest.stat().st_size == size and sha256_of(dest) == oid:
            meta = by_rel[rel]["mat_integrity"] if rel in by_rel and "mat_integrity" in by_rel[rel] else inspect_mat_integrity(dest)
            entry = {
                "file": dest.name,
                "rel_path": rel,
                "class": cls,
                "condition": cond,
                "speed_hz": spd,
                "bytes": size,
                "sha256": oid,
                "mat_integrity": meta,
            }
            entries.append(entry)
            _save_manifest(args.manifest, entries, planned)
            print(f"[{i}/{len(planned)}] verified cached {rel}", flush=True)
            continue

        print(f"[{i}/{len(planned)}] downloading {rel} ({size / 2**20:.1f} MB)", flush=True)
        chunk_dir = out / ".chunks" / rel.replace("/", "_")
        chunk_dir.mkdir(parents=True, exist_ok=True)
        n_chunks = math.ceil(size / CHUNK)
        ranges = [(k, k * CHUNK, min((k + 1) * CHUNK - 1, size - 1)) for k in range(n_chunks)]
        pending = [
            (chunk_dir / f"{k:04d}.bin", s, e)
            for k, s, e in ranges
            if not ((chunk_dir / f"{k:04d}.bin").exists() and (chunk_dir / f"{k:04d}.bin").stat().st_size == e - s + 1)
        ]
        try:
            with ThreadPoolExecutor(max_workers=args.threads) as pool:
                futs = [pool.submit(fetch_chunk, f"{MEDIA}/{rel}", s, e, p) for p, s, e in pending]
                for fu in as_completed(futs):
                    fu.result()
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED downloading {rel}: {exc}", flush=True)
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with open(part, "wb") as wf:
            for k, s, e in ranges:
                p = chunk_dir / f"{k:04d}.bin"
                with open(p, "rb") as rf:
                    while True:
                        blk = rf.read(1 << 20)
                        if not blk:
                            break
                        wf.write(blk)
        actual_sha = sha256_of(part)
        if part.stat().st_size != size or actual_sha != oid:
            print(f"  HASH/SIZE MISMATCH for {rel}: size={part.stat().st_size}!={size} or sha mismatch", flush=True)
            continue
        os.replace(part, dest)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        meta = inspect_mat_integrity(dest)
        entry = {
            "file": dest.name,
            "rel_path": rel,
            "class": cls,
            "condition": cond,
            "speed_hz": spd,
            "bytes": size,
            "sha256": oid,
            "mat_integrity": meta,
        }
        entries.append(entry)
        _save_manifest(args.manifest, entries, planned)
        print(f"  VERIFIED {dest.name} ({meta['sample_rate']} Hz, {meta['n_samples']} samples, finite={meta['all_finite']})", flush=True)

    print(f"[download_holdout] Complete: {len(entries)}/{len(planned)} verified.", flush=True)


if __name__ == "__main__":
    main()

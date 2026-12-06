"""Robust WT-Planetary fetcher using one file per HTTP range.

The original shared-file downloader could stall indefinitely on the last
8 MB chunk.  This version writes each range to its own file, retries whole
chunks, verifies the LFS sha256 before publishing, and resumes completed
chunks across runs.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ("https://media.githubusercontent.com/media/"
         "Liudd-BJUT/WT-planetary-gearbox-dataset/master")
RAW = ("https://raw.githubusercontent.com/"
       "Liudd-BJUT/WT-planetary-gearbox-dataset/master")
CLASS_PREFIX = {"healthy": "N", "broken": "B", "missing_tooth": "M",
                "root_crack": "R", "wear": "W"}
SPEEDS = (20, 25, 30, 35)
CONDITIONS = (1, 2)
CHUNK = 8 << 20


def rel_path(cls: str, cond: int, speed: int) -> str:
    return f"{cls}/{cond}/{CLASS_PREFIX[cls]}{cond}_{speed}.MAT"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pointer(rel: str, prefix: str) -> tuple[int, str]:
    url = f"{prefix}{RAW}/{rel}"
    r = requests.get(url, timeout=(20, 45))
    r.raise_for_status()
    m_size = re.search(r"size (\d+)", r.text)
    m_oid = re.search(r"oid sha256:([0-9a-f]{64})", r.text)
    if not m_size or not m_oid:
        raise RuntimeError(f"bad pointer for {rel}: {r.text[:100]}")
    return int(m_size.group(1)), m_oid.group(1)


def fetch_chunk(url: str, start: int, end: int, dest: Path,
                retries: int = 8) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    for attempt in range(retries):
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                              stream=True, timeout=(15, 25)) as r:
                if r.status_code != 206:
                    raise IOError(f"status {r.status_code}")
                expected = end - start + 1
                with open(tmp, "wb") as f:
                    n = 0
                    for block in r.iter_content(1 << 20):
                        if block:
                            f.write(block)
                            n += len(block)
                if n != expected:
                    raise IOError(f"short chunk {n} != {expected}")
            os.replace(tmp, dest)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"    chunk {start}-{end} attempt {attempt+1}: {str(exc)[:70]}",
                  flush=True)
            time.sleep(min(2 ** attempt, 15))
    raise IOError(f"chunk failed: {start}-{end}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wt_planetary")
    ap.add_argument("--classes", nargs="+", default=list(CLASS_PREFIX))
    ap.add_argument("--conditions", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--speeds", nargs="+", type=int, default=[20, 25, 30, 35])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prefix", default="",
                    help="GitHub media proxy prefix; empty string means direct")
    ap.add_argument("--all", action="store_true",
                    help="fetch all 40 files instead of the 25-file ud25 budget")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    if args.all:
        files = [rel_path(c, cond, s) for c in CLASS_PREFIX
                 for cond in CONDITIONS for s in SPEEDS]
    else:
        files = [rel_path(c, cond, s) for c in args.classes
                 for cond in args.conditions for s in args.speeds]
    # Overlap of the two defaults means all requested combinations; for the
    # budget run we explicitly restrict to cond1 all speeds + cond2 20.
    if not args.all and args.conditions == [1, 2] and args.speeds == [20, 25, 30, 35]:
        files = [rel_path(c, 1, s) for c in args.classes for s in SPEEDS]
        files += [rel_path(c, 2, 20) for c in args.classes]

    print(f"target {len(files)} files -> {out}", flush=True)
    ok, skipped = 0, 0
    for i, rel in enumerate(files, 1):
        dest = out / rel
        size, oid = pointer(rel, "")
        if dest.exists() and dest.stat().st_size == size and sha256_of(dest) == oid:
            print(f"[{i}/{len(files)}] skip verified {rel}", flush=True)
            skipped += 1
            continue
        print(f"[{i}/{len(files)}] {rel} ({size/2**20:.0f} MB)", flush=True)
        chunk_dir = out / ".chunks" / rel.replace("/", "_")
        chunk_dir.mkdir(parents=True, exist_ok=True)
        n_chunks = math.ceil(size / CHUNK)
        ranges = [(k, k * CHUNK, min((k + 1) * CHUNK - 1, size - 1))
                  for k in range(n_chunks)]
        pending = []
        for k, s, e in ranges:
            p = chunk_dir / f"{k:04d}.bin"
            if p.exists() and p.stat().st_size == e - s + 1:
                continue
            pending.append((p, s, e))
        print(f"  {len(pending)}/{n_chunks} chunks to fetch", flush=True)
        url = f"{args.prefix}{MEDIA}/{rel}"
        try:
            with ThreadPoolExecutor(max_workers=args.threads) as pool:
                futs = [pool.submit(fetch_chunk, url, s, e, p)
                        for p, s, e in pending]
                for fu in as_completed(futs):
                    fu.result()
        except Exception as exc:  # noqa: BLE001
            print(f"  file failed: {exc}", flush=True)
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with open(part, "wb") as wf:
            for k, s, e in ranges:
                p = chunk_dir / f"{k:04d}.bin"
                if not p.exists() or p.stat().st_size != e - s + 1:
                    raise SystemExit(f"missing chunk {p}")
                with open(p, "rb") as rf:
                    while True:
                        block = rf.read(1 << 20)
                        if not block:
                            break
                        wf.write(block)
        if part.stat().st_size != size or sha256_of(part) != oid:
            print(f"  hash/size verification FAILED for {rel}", flush=True)
            continue
        os.replace(part, dest)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        ok += 1
        print(f"  verified {dest} ({dest.stat().st_size/2**20:.0f} MB)", flush=True)
    print(f"\nverified {ok}, skipped {skipped}, total {len(files)}", flush=True)


if __name__ == "__main__":
    main()

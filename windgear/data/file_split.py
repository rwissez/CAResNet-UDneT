"""Materialize a leakage-safe, file-level split for real recordings.

The dataset is organised as ``root/<class>/<condition>/<prefix><condition>_<speed>.MAT``.
A source recording is assigned to exactly one split *before* any window is cut,
so neighbouring windows can never leak across train/calib/test.

The helper writes a manifest with source path, size, sha256 and inode.  The
manifest is the audit trail for the claim "no original recording crosses
splits"; hard links are used so the split tree does not duplicate ~12 GB.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

SPLITS = ("train", "calib", "test", "test_ood")
SIGNAL_SUFFIXES = {".mat", ".npy", ".npz", ".csv", ".txt"}

_NAME_RE = re.compile(r"([A-Za-z])(\d)_(\d{2,4})$")


class UnassignedRecordingError(RuntimeError):
    """Raised when a recording does not match any split rule."""


@dataclass(frozen=True)
class FileSplitRules:
    """Named set of condition/speed predicates, one per split."""

    name: str
    rules: Dict[str, Callable[[int, int], bool]]

    def split_for(self, condition: int, speed: int) -> Optional[str]:
        matches = [s for s in SPLITS if s in self.rules and self.rules[s](condition, speed)]
        if len(matches) > 1:
            raise ValueError(
                f"rules {self.name} assign condition={condition} speed={speed} "
                f"to multiple splits: {matches}"
            )
        return matches[0] if matches else None


# 25-file budget: condition-1 20/25 train, condition-1 30 calib,
# condition-1 35 in-domain test, condition-2 20 cross-condition OOD.
UD25 = FileSplitRules(
    name="ud25",
    rules={
        "train": lambda c, s: c == 1 and s in (20, 25),
        "calib": lambda c, s: c == 1 and s == 30,
        "test": lambda c, s: c == 1 and s == 35,
        "test_ood": lambda c, s: c == 2 and s == 20,
    },
)


def parse_record_name(name: str) -> tuple[int, int]:
    """Parse ``N1_20.MAT`` / ``B2_35.MAT`` into ``(condition, speed)``."""
    stem = Path(name).stem
    match = _NAME_RE.search(stem)
    if not match:
        raise ValueError(f"cannot parse condition/speed from recording name: {name!r}")
    return int(match.group(2)), int(match.group(3))


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def plan_file_split(root: str | Path, class_names: Sequence[str],
                    rules: FileSplitRules,
                    require_all: bool = True) -> pd.DataFrame:
    """Return one row per recording assigned to a split.

    Parameters
    ----------
    root : directory with ``<class>/<condition>/*.MAT``
    class_names : ordered five-class list
    rules : named predicates per split
    require_all : fail if a recording matches no rule (avoids silent omissions)
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"data root does not exist: {root}")
    rows: List[dict] = []
    unused: List[Path] = []
    for cls in class_names:
        cdir = root / cls
        if not cdir.is_dir():
            raise FileNotFoundError(f"missing class directory: {cdir}")
        for src in sorted(p for p in cdir.rglob("*") if p.is_file()):
            if src.suffix.lower() not in SIGNAL_SUFFIXES:
                continue
            cond, speed = parse_record_name(src.name)
            split = rules.split_for(cond, speed)
            if split is None:
                unused.append(src)
                continue
            rows.append({
                "split": split,
                "class": cls,
                "condition": cond,
                "speed": speed,
                "file": src.name,
                "source": str(src),
                "size_bytes": int(src.stat().st_size),
            })
    if require_all and unused:
        names = ", ".join(str(p) for p in unused[:8])
        raise UnassignedRecordingError(
            f"{len(unused)} recording(s) match no split rule in {rules.name}: {names}"
        )
    if not rows:
        raise RuntimeError(f"no recordings found under {root}")
    return pd.DataFrame(rows)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        # Reuse an existing hard link only when it is the same physical file.
        if dst.stat().st_ino == src.stat().st_ino and dst.stat().st_size == src.stat().st_size:
            return
        raise FileExistsError(f"destination already exists with different content: {dst}")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def materialize_file_split(plan: pd.DataFrame, out: str | Path,
                           manifest_path: str | Path | None = None,
                           hashes: bool = True) -> pd.DataFrame:
    """Create ``out/<split>/<class>/<file>`` and return the verified manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hashes_cache: Dict[str, str] = {}
    rows = []
    for _, r in plan.iterrows():
        src = Path(str(r["source"]))
        dst = out / str(r["split"]) / str(r["class"]) / str(r["file"])
        _link_or_copy(src, dst)
        sha = ""
        if hashes:
            key = str(src.resolve())
            if key not in hashes_cache:
                hashes_cache[key] = sha256_of(src)
            sha = hashes_cache[key]
        rows.append({
            "split": str(r["split"]),
            "class": str(r["class"]),
            "condition": int(r["condition"]),
            "speed": int(r["speed"]),
            "file": str(r["file"]),
            "source": str(src.resolve()),
            "size_bytes": int(dst.stat().st_size),
            "sha256": sha,
            "inode": int(dst.stat().st_ino),
        })
    manifest = pd.DataFrame(rows)
    verify_manifest(manifest, out)
    path = Path(manifest_path) if manifest_path else out / "split_manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False, encoding="utf-8-sig")
    summary = {
        "rules": "file-level, one recording -> one split",
        "splits": {
            split: {
                "files": int((manifest["split"] == split).sum()),
                "classes": sorted(manifest.loc[manifest["split"] == split, "class"].unique().tolist()),
                "conditions": sorted(manifest.loc[manifest["split"] == split, "condition"].unique().tolist()),
                "speeds": sorted(int(v) for v in manifest.loc[manifest["split"] == split, "speed"].unique()),
            }
            for split in SPLITS if (manifest["split"] == split).any()
        },
        "total_files": int(len(manifest)),
        "total_bytes": int(manifest["size_bytes"].sum()),
        "n_unique_sources": int(manifest["source"].nunique()),
        "n_unique_inodes": int(manifest["inode"].nunique()),
    }
    path.with_name("split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def verify_manifest(manifest: pd.DataFrame, out: str | Path | None = None) -> None:
    """Assert the invariant that a source/inode appears in exactly one split."""
    required = {"split", "class", "file", "source", "size_bytes", "inode"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {sorted(missing)}")
    if manifest["split"].isna().any():
        raise ValueError("manifest contains rows without a split")
    if manifest["source"].duplicated().any():
        dup = manifest.loc[manifest["source"].duplicated(), "source"].tolist()
        raise ValueError(f"source recording assigned more than once: {dup[:5]}")
    inode_splits = manifest.groupby("inode")["split"].nunique()
    if (inode_splits > 1).any():
        bad = inode_splits[inode_splits > 1].index.tolist()
        raise ValueError(f"physical file (inode) appears in multiple splits: {bad[:5]}")
    if out is not None:
        base = Path(out)
        for _, r in manifest.iterrows():
            p = base / r["split"] / r["class"] / r["file"]
            if not p.exists():
                raise FileNotFoundError(f"materialized file missing: {p}")
            if p.stat().st_size != int(r["size_bytes"]):
                raise ValueError(f"size mismatch for {p}")
            if p.stat().st_ino != int(r["inode"]):
                raise ValueError(f"inode mismatch for {p}")


def used_split_files(out: str | Path) -> pd.DataFrame:
    """Read the manifest of an already materialized split tree."""
    path = Path(out) / "split_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing split manifest: {path}")
    manifest = pd.read_csv(path, encoding="utf-8-sig")
    verify_manifest(manifest, out)
    return manifest


__all__ = [
    "SPLITS", "FileSplitRules", "UD25", "parse_record_name", "sha256_of",
    "plan_file_split", "materialize_file_split", "verify_manifest",
    "used_split_files", "UnassignedRecordingError",
]

"""Leakage-safety tests for the file-level real-data split."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.data.file_split import (  # noqa: E402
    UD25, UnassignedRecordingError, materialize_file_split, parse_record_name,
    plan_file_split, verify_manifest,
)


CLASSES = ["healthy", "broken"]


def _make_tree(root: Path) -> None:
    for cls in CLASSES:
        prefix = "N" if cls == "healthy" else "B"
        for cond in (1, 2):
            for speed in (20, 25, 30, 35):
                d = root / cls / str(cond)
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{prefix}{cond}_{speed}.MAT").write_bytes(
                    f"{cls}-{cond}-{speed}".encode() * 8
                )


def test_parse_record_name():
    assert parse_record_name("N1_20.MAT") == (1, 20)
    assert parse_record_name("B2_35.mat") == (2, 35)
    with pytest.raises(ValueError):
        parse_record_name("notes.txt")


def test_ud25_plan_and_materialize(tmp_path):
    raw = tmp_path / "raw"
    out = tmp_path / "split"
    _make_tree(raw)
    plan = plan_file_split(raw, CLASSES, UD25, require_all=False)
    # 2 classes x (train 2 + calib 1 + test 1 + ood 1) = 10 planned files
    assert len(plan) == 10
    assert plan.groupby("split").size().to_dict() == {
        "train": 4, "calib": 2, "test": 2, "test_ood": 2,
    }
    manifest = materialize_file_split(plan, out, hashes=False)
    assert len(manifest) == 10
    assert manifest["source"].is_unique
    assert manifest["inode"].is_unique
    # verify that reading the materialized manifest is stable
    reread = pd.read_csv(out / "split_manifest.csv", encoding="utf-8-sig")
    verify_manifest(reread, out)


def test_unassigned_recording_is_not_silently_dropped(tmp_path):
    raw = tmp_path / "raw"
    _make_tree(raw)
    (raw / "healthy" / "1" / "N1_15.MAT").write_bytes(b"unmatched")
    with pytest.raises(UnassignedRecordingError):
        plan_file_split(raw, CLASSES, UD25, require_all=True)


def test_verify_manifest_rejects_cross_split_inode(tmp_path):
    raw = tmp_path / "raw"
    _make_tree(raw)
    plan = plan_file_split(raw, CLASSES, UD25, require_all=False)
    manifest = materialize_file_split(plan, tmp_path / "split", hashes=False)
    bad = manifest.copy()
    # Move one train row's inode to test_ood: physical leakage.
    bad.loc[bad["split"] == "train", "inode"] = bad.loc[bad["split"] == "test_ood", "inode"].iloc[0]
    with pytest.raises(ValueError, match="multiple splits"):
        verify_manifest(bad)

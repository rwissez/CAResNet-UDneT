"""Regression: directory names ending in .MAT must not be treated as recordings."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.data.mat_io import list_recordings  # noqa: E402


def test_list_recordings_ignores_mat_named_directories(tmp_path):
    (tmp_path / "real.MAT").write_bytes(b"x")
    (tmp_path / "fake.MAT").mkdir()
    (tmp_path / "notes.md").write_text("not a signal", encoding="utf-8")
    found = list_recordings(tmp_path)
    assert found == [tmp_path / "real.MAT"]

"""Metadata parsing regression for presplit WT-Planetary trees."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.data.dataset import _parse_meta  # noqa: E402


def test_presplit_condition_and_speed_parsed_from_filename(tmp_path):
    d = tmp_path / "train" / "healthy"
    d.mkdir(parents=True)
    p = d / "N1_35.MAT"
    p.write_bytes(b"x")
    cond, speed = _parse_meta(p)
    assert cond == "1"
    assert speed == 35.0

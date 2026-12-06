"""Inventory and completeness check for the WT-Planetary download."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASSES = ["healthy", "broken", "missing_tooth", "root_crack", "wear"]
PREFIX = {"healthy": "N", "broken": "B", "missing_tooth": "M",
          "root_crack": "R", "wear": "W"}
SPEEDS = [20, 25, 30, 35]
CONDITIONS = [1, 2]


def rel(cls: str, cond: int, speed: int) -> str:
    return f"{cls}/{cond}/{PREFIX[cls]}{cond}_{speed}.MAT"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/wt_planetary")
    ap.add_argument("--out", default="outputs/data_inventory.csv")
    args = ap.parse_args()
    root = Path(args.root)
    if not root.is_absolute():
        root = ROOT / root

    rows = []
    for cls in CLASSES:
        for cond in CONDITIONS:
            for speed in SPEEDS:
                p = root / rel(cls, cond, speed)
                part = p.with_name(p.name + ".part")
                row = {
                    "class": cls, "condition": cond, "speed": speed,
                    "file": p.name, "expected_path": str(p),
                    "present": p.exists(),
                    "size_bytes": p.stat().st_size if p.exists() else 0,
                    "size_mb": round(p.stat().st_size / 2 ** 20, 1) if p.exists() else 0.0,
                    "partial_file": part.exists(),
                    "partial_mb": round(part.stat().st_size / 2 ** 20, 1) if part.exists() else 0.0,
                }
                rows.append(row)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"root: {root}")
    print(f"complete files: {int(df['present'].sum())}/{len(df)}")
    for cond in CONDITIONS:
        print(f"\ncondition {cond}:")
        print(df[df["condition"] == cond]
              .pivot(index="class", columns="speed", values="present")
              .reindex(CLASSES)[SPEEDS].to_string())
    missing = df[~df["present"]]
    if len(missing):
        print("\nmissing:")
        for _, r in missing.iterrows():
            print(f"  {r['expected_path']}")
    print(f"\nmanifest -> {out}")
    print(json.dumps({
        "present_files": int(df["present"].sum()),
        "total_size_gb": round(df["size_bytes"].sum() / 2 ** 30, 2),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

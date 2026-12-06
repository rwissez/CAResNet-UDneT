"""Create the 25-file real-data split tree from the raw WT-Planetary download.

Example:
    python scripts/make_ud_split.py --root data/wt_planetary --out data/wt_5class
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.data.file_split import (  # noqa: E402
    UD25, materialize_file_split, plan_file_split,
)

CLASS_NAMES = ["healthy", "broken", "missing_tooth", "root_crack", "wear"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/wt_planetary")
    ap.add_argument("--out", default="data/wt_5class")
    ap.add_argument("--profile", default="ud25", choices=["ud25"])
    ap.add_argument("--allow-unused", action="store_true")
    ap.add_argument("--no-hash", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    if not root.is_absolute():
        root = ROOT / root
    if not out.is_absolute():
        out = ROOT / out

    rules = {"ud25": UD25}[args.profile]
    plan = plan_file_split(root, CLASS_NAMES, rules,
                           require_all=not args.allow_unused)
    manifest = materialize_file_split(plan, out, hashes=not args.no_hash)

    print(json.dumps({
        "profile": rules.name,
        "root": str(root),
        "out": str(out),
        "files": int(len(manifest)),
        "splits": {str(k): int(v) for k, v in manifest.groupby("split").size().items()},
        "classes": {f"{s}/{c}": int(n) for (s, c), n in
                    manifest.groupby(["split", "class"]).size().items()},
        "manifest": str(out / "split_manifest.csv"),
    }, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()

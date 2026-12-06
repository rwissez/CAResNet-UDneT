"""从已有 metrics.json 重建实验汇总（不重新训练）。

python scripts/aggregate.py --exp outputs/synthetic_demo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.experiment import aggregate_experiment  # noqa: E402
from windgear.util import setup_logging  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="实验目录，如 outputs/synthetic_demo")
    args = ap.parse_args()
    setup_logging()
    exp = Path(args.exp)
    if not exp.is_absolute():
        exp = ROOT / exp
    df = aggregate_experiment(exp)
    cols = ["model", "seed", "accuracy", "macro_f1", "ece_before", "ece_after",
            "aurc", "auroc_err", "selective_coverage", "selective_risk", "temperature"]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()

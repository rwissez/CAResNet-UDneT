"""生成 WT-Planetary 风格的仿真数据（用于在没有真实数据时跑通全流程）。

python scripts/make_synthetic.py --out data/synthetic --difficulty 0.55 --force
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.data.synthetic import SimConfig, generate_dataset  # noqa: E402
from windgear.util import setup_logging  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--n-channels", type=int, default=1, choices=[1, 2])
    ap.add_argument("--difficulty", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    setup_logging()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists() and any(out.iterdir()) and not args.force:
        print(f"{out} 已存在，使用 --force 覆盖")
        return
    if out.exists() and args.force:
        import shutil
        shutil.rmtree(out)

    cfg = SimConfig(duration=args.duration, n_channels=args.n_channels,
                    difficulty=args.difficulty, seed=args.seed)
    info = generate_dataset(out, cfg)
    print(f"完成：{info['n_recordings']} 段记录 -> {out}")


if __name__ == "__main__":
    main()

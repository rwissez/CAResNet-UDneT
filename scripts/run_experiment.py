"""命令行入口：训练 + 校准 + 评估 + 汇总。

示例
----
python scripts/run_experiment.py --config configs/synthetic.json \
    --models cnn1d resnet1d caresnet --seeds 0 1 2 --exp synthetic_demo
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.config import load_config, resolve_path, save_config  # noqa: E402
from windgear.data.dataset import build_datasets  # noqa: E402
from windgear.experiment import run_experiment  # noqa: E402
from windgear.util import setup_logging  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", nargs="+", default=["cnn1d", "resnet1d", "caresnet"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--exp", default="exp")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", dest="overrides", nargs="*", default=None,
                    help="配置覆盖，如 data.window_length=2048")
    ap.add_argument("--no-retrain", action="store_true",
                    help="已有 best.pt 时直接复用")
    ap.add_argument("--force-retrain", action="store_true",
                    help="即使 metrics.json/best.pt 已存在也重新训练（会覆盖）")
    ap.add_argument("--skip-quality", action="store_true")
    args = ap.parse_args()

    setup_logging()

    cfg = load_config(args.config, args.overrides)
    out_root = resolve_path(cfg["output"]["root"])
    exp_dir = out_root / args.exp
    save_config(cfg, exp_dir / "config.json")

    datasets = build_datasets(cfg, run_quality=not args.skip_quality)
    df = run_experiment(cfg, args.models, args.seeds, out_root, args.device,
                        args.exp, retrain=not args.no_retrain, datasets=datasets,
                        force_retrain=args.force_retrain)
    print("\n=== 结果 ===")
    cols = ["model", "seed", "accuracy", "ece_before", "ece_after", "aurc",
            "selective_coverage", "selective_risk"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()

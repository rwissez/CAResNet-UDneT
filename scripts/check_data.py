"""真实数据集结构检查：先确认 .MAT 里到底是什么，再谈训练。

python scripts/check_data.py --root data/wt_planetary --layout flat
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from windgear.data.mat_io import describe_channels, list_recordings  # noqa: E402
from windgear.data.quality import quality_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--layout", default="flat", choices=["flat", "presplit"])
    ap.add_argument("--fs", type=float, default=48000)
    ap.add_argument("--window-length", type=int, default=2048)
    ap.add_argument("--channels", nargs="+", type=int, default=[0],
                    help="只检查这些通道（默认 0；真实数据里 ch2/ch3 是转速/键相，"
                         "按全通道检查会误报 near_constant）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
    root = Path(args.root)
    if not root.is_absolute():
        root = ROOT / root
    files = list_recordings(root)
    # 只保留"类别目录/文件"结构下的文件，避免把 recordings.csv 之类的清单当成信号
    min_parts = 3 if args.layout == "presplit" else 2
    files = [p for p in files if len(p.relative_to(root).parts) >= min_parts]
    if not files:
        print(f"没有在 {root} 下找到 .mat/.npy/.csv 文件")
        return

    class_of, cond_of = {}, {}
    for p in files:
        rel = p.relative_to(root)
        parts = rel.parts
        if args.layout == "presplit" and len(parts) >= 3:
            class_of[str(p)] = parts[1]
        else:
            class_of[str(p)] = parts[0]
        if args.layout == "presplit":
            # presplit path is split/class/file; the condition is encoded in
            # the recording name (N1_35 -> condition 1), not in the parent dir.
            match = re.search(r"[A-Za-z](\d)_", p.name)
            cond_of[str(p)] = match.group(1) if match else ""
        else:
            cond_of[str(p)] = p.parent.name

    print(f"\n共 {len(files)} 个文件，目录 {root}")
    from collections import Counter
    counts = Counter(class_of.values())
    for k, v in counts.items():
        print(f"  {k:16s} {v:4d} 个文件")

    print("\n每个类别抽样一个文件检查结构：")
    seen = set()
    for p in files:
        c = class_of[str(p)]
        if c in seen:
            continue
        seen.add(c)
        try:
            info = describe_channels(p)
            n = info["n_samples"]
            print(f"  {c:16s} {p.name:20s} shape={info['shape']} "
                  f"时长≈{n / args.fs:.1f}s")
        except Exception as exc:
            print(f"  {c:16s} {p.name:20s} 读取失败: {exc}")

    out = Path(args.out) if args.out else ROOT / "outputs" / "quality" / root.name
    df = quality_report(files, class_of, cond_of, fs=args.fs,
                        window_length=args.window_length, out_dir=out,
                        channels=args.channels)
    bad = df[df["usable"] == 0]
    print(f"\n质量检测完成：{len(df)} 个文件，{len(bad)} 个被标记")
    if len(bad):
        print(bad[["file", "class", "flags"]].head(10).to_string(index=False))
    print(f"报告目录：{out}")


if __name__ == "__main__":
    main()

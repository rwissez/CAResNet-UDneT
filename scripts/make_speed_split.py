"""把扁平的真实数据目录整理成按"工况/转速"留出的 presplit 结构（硬链接，不复制数据）。

划分策略（WT-Planetary，每类 = 2 工况 × 4 转速 = 8 个文件）：

    train      : 工况 1，全部转速 20/25/30/35   -> 每类 4 个，共 20 个
    calib      : 工况 2，转速 20                -> 每类 1 个，共 5 个
    test       : 工况 2，转速 25                -> 每类 1 个，共 5 个
    test_ood   : 工况 2，转速 30/35             -> 每类 2 个，共 10 个

即"按工况留出"：test 是未见工况 + 已见转速，test_ood 是未见工况 + 更高转速，
和仿真实验里 test / test_ood 的语义一致，同时 40 个文件全部用上。

用法：
    python scripts/make_speed_split.py --root data/wt_planetary --out data/wt_split
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RULES = {
    "train": lambda cond, speed: cond == 1,
    "calib": lambda cond, speed: cond == 2 and speed == 20,
    "test": lambda cond, speed: cond == 2 and speed == 25,
    "test_ood": lambda cond, speed: cond == 2 and speed in (30, 35),
}


def parse(name: str) -> tuple[int | None, int | None]:
    m = re.search(r"_(\d{2})\.(?:MAT|mat|npy)$", name)
    if not m:
        return None, None
    speed = int(m.group(1))
    cond = int(re.search(r"[A-Za-z](\d)_", name).group(1)) if re.search(r"[A-Za-z](\d)_", name) else None
    return cond, speed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/wt_planetary")
    ap.add_argument("--out", default="data/wt_split")
    ap.add_argument("--mode", default="speed-holdout",
                    choices=["speed-holdout", "cond1-flat"],
                    help="speed-holdout: 按工况/转速留出的 presplit 树；"
                         "cond1-flat: 只把工况 1 的文件硬链接成扁平树（数据不全时用）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root, out = ROOT / args.root, ROOT / args.out
    files = sorted(root.glob("*/*/*.MAT"))
    if not files:
        print(f"{root} 下没有找到 类别/工况/*.MAT")
        return

    if args.mode == "cond1-flat":
        n = 0
        for f in files:
            cond, _ = parse(f.name)
            cls = f.parent.parent.name
            if cond != 1:
                continue
            dst = out / cls / f.name
            print(f"    {f.relative_to(root)} -> {dst.relative_to(out)}")
            n += 1
            if args.dry_run:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            try:
                dst.hardlink_to(f)
            except OSError:
                import shutil

                shutil.copy2(f, dst)
        print(f"共 {n} 个工况 1 文件 -> {out}（flat 布局，随机按文件划分）")
        return

    plan: dict[str, list[Path]] = {k: [] for k in RULES}
    skipped = []
    for f in files:
        cls = f.parent.parent.name
        cond, speed = parse(f.name)
        if cond is None or speed is None:
            skipped.append(f)
            continue
        for split, rule in RULES.items():
            if rule(cond, speed):
                plan[split].append(f)
                break
        else:
            skipped.append(f)

    for split, items in plan.items():
        print(f"{split:9s} {len(items):3d} 个文件")
        for src in items:
            cls = src.parent.parent.name
            dst = out / split / cls / src.name
            print(f"    {src.relative_to(root)} -> {dst.relative_to(out)}")
            if args.dry_run:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            try:
                dst.hardlink_to(src)
            except OSError:  # 跨盘等情况下退化为复制
                import shutil

                shutil.copy2(src, dst)

    if skipped:
        print(f"\n未使用 {len(skipped)} 个文件：")
        for f in skipped:
            print(f"    {f.relative_to(root)}")


if __name__ == "__main__":
    main()

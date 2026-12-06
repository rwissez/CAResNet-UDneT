"""WT-Planetary 数据集下载器（支持断点续传与校验）。

数据仓库：https://github.com/Liudd-BJUT/WT-planetary-gearbox-dataset
40 个 .MAT 文件通过 Git-LFS 存放，每个约 466 MB，总计约 19 GB。

本脚本直接调用 GitHub LFS 的 media 地址下载，并用 raw 地址上的 LFS
pointer 文件校验 sha256 / 大小，避免下到半截或被墙中断后无法判断。

用法
----
# 先看清单
python scripts/download_wt.py --list
# 只下正常+断齿、转速 20/25 的 8 个文件（约 3.7 GB，够跑一遍五分类）
python scripts/download_wt.py --classes healthy broken --speeds 20 25
# 全量（19 GB，慢）
python scripts/download_wt.py
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

BASE_MEDIA = ("https://media.githubusercontent.com/media/"
              "Liudd-BJUT/WT-planetary-gearbox-dataset/master")
BASE_RAW = ("https://raw.githubusercontent.com/"
            "Liudd-BJUT/WT-planetary-gearbox-dataset/master")

CLASS_PREFIX = {
    "healthy": "N",
    "broken": "B",
    "missing_tooth": "M",
    "root_crack": "R",
    "wear": "W",
}
SPEEDS = (20, 25, 30, 35)
CONDITIONS = (1, 2)


def rel_path(cls: str, cond: int, speed: int) -> str:
    name = f"{CLASS_PREFIX[cls]}{cond}_{speed}.MAT"
    return f"{cls}/{cond}/{name}"


def list_files(classes: List[str], speeds: List[int], conditions: List[int]) -> List[Tuple[str, str]]:
    out = []
    for cls in classes:
        for cond in conditions:
            for speed in speeds:
                out.append((rel_path(cls, cond, speed), f"{cls}/{cond}"))
    return out


def fetch_pointer(rel: str, timeout: int = 60) -> Optional[Dict[str, object]]:
    """读取 LFS pointer，返回 {'size': int, 'oid': sha256}。"""
    for attempt in range(3):
        try:
            r = requests.get(f"{BASE_RAW}/{rel}", timeout=timeout)
            r.raise_for_status()
            text = r.text
            m_size = re.search(r"size (\d+)", text)
            m_oid = re.search(r"oid sha256:([0-9a-f]{64})", text)
            if not m_size or not m_oid:
                return None
            return {"size": int(m_size.group(1)), "oid": m_oid.group(1)}
        except Exception as exc:  # 网络抖动
            print(f"  pointer 获取失败 ({attempt + 1}/3): {exc}")
            time.sleep(2)
    return None


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_file(rel: str, out_root: Path, expected_size: Optional[int] = None,
                  expected_sha: Optional[str] = None, retries: int = 8) -> bool:
    dest = out_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        if not expected_sha or sha256_of(dest) == expected_sha:
            print(f"  已存在且校验通过: {dest.name}")
            return True

    url = f"{BASE_MEDIA}/{rel}"
    for attempt in range(retries):
        pos = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        mode = "ab" if pos else "wb"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if pos and r.status_code != 206:
                    pos, mode = 0, "wb"
                r.raise_for_status()
                total = expected_size or (int(r.headers.get("Content-Length", 0)) + pos)
                t0, last = time.time(), time.time()
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if not chunk:
                            continue
                        f.write(chunk)
                        pos += len(chunk)
                        if time.time() - last > 10:
                            speed = pos / 2 ** 20 / max(time.time() - t0, 1e-6)
                            pct = 100 * pos / total if total else 0
                            print(f"  {dest.name}: {pos / 2 ** 20:.0f}/{total / 2 ** 20:.0f} MB "
                                  f"({pct:.1f}%, {speed:.2f} MB/s)", flush=True)
                            last = time.time()
            if expected_size and tmp.stat().st_size != expected_size:
                raise IOError(f"大小不符 {tmp.stat().st_size} != {expected_size}")
            if expected_sha and sha256_of(tmp) != expected_sha:
                raise IOError("sha256 校验失败")
            tmp.replace(dest)
            print(f"  完成: {dest.name} ({dest.stat().st_size / 2 ** 20:.0f} MB)")
            return True
        except Exception as exc:
            print(f"  第 {attempt + 1}/{retries} 次下载中断: {exc}")
            time.sleep(min(2 ** attempt, 30))
    print(f"  放弃: {dest.name}（.part 已保留，可重新运行续传）")
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wt_planetary")
    ap.add_argument("--classes", nargs="+", default=list(CLASS_PREFIX),
                    choices=list(CLASS_PREFIX))
    ap.add_argument("--speeds", nargs="+", type=int, default=list(SPEEDS))
    ap.add_argument("--conditions", nargs="+", type=int, default=list(CONDITIONS))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-verify", action="store_true",
                    help="跳过 sha256 校验（更快，但无法发现内容损坏）")
    args = ap.parse_args()

    root = Path(args.out)
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[1] / root

    files = list_files(args.classes, args.speeds, args.conditions)
    print(f"目标: {len(files)} 个文件 -> {root}")
    if args.list:
        for rel, _ in files:
            print("  " + rel)
        return

    ok = 0
    for i, (rel, _) in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {rel}")
        pointer = None if args.no_verify else fetch_pointer(rel)
        size = int(pointer["size"]) if pointer else None
        sha = str(pointer["oid"]) if pointer else None
        if pointer:
            print(f"  期望 {size / 2 ** 20:.0f} MB")
        ok += int(download_file(rel, root, size, sha))

    print(f"\n完成 {ok}/{len(files)} 个文件")
    if ok == len(files):
        print("提示：下一步用 configs/wt_planetary.json 运行，例如")
        print("  python scripts/run_experiment.py --config configs/wt_planetary.json "
              "--models cnn1d resnet1d caresnet --seeds 0 1 2 --exp wt_real")


if __name__ == "__main__":
    main()

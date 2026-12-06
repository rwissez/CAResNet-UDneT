"""WT-Planetary 并行分块下载器（单流只有 ~0.2 MB/s，8 线程并发可显著提速）。

每个文件切成固定大小的块，多个线程各自用 HTTP Range 拉取，写入文件对应偏移；
支持断点续传（按已完成的块跳过）、大小与 sha256 校验、失败重试。

用法：
    python scripts/download_wt_parallel.py --classes healthy broken --speeds 20 25
    python scripts/download_wt_parallel.py --classes healthy --speeds 20 --threads 8
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE_MEDIA = ("https://media.githubusercontent.com/media/"
              "Liudd-BJUT/WT-planetary-gearbox-dataset/master")
BASE_RAW = ("https://raw.githubusercontent.com/"
            "Liudd-BJUT/WT-planetary-gearbox-dataset/master")

CLASS_PREFIX = {"healthy": "N", "broken": "B", "missing_tooth": "M",
                "root_crack": "R", "wear": "W"}
SPEEDS = (20, 25, 30, 35)
CONDITIONS = (1, 2)
CHUNK = 8 << 20  # 8 MB

# GitHub media 在部分网络下直连不可达，按顺序尝试这些前缀（"" 表示直连）
DEFAULT_PREFIXES = ["https://gh-proxy.com/", "https://ghfast.top/", "https://ghproxy.net/", ""]


def rel_path(cls: str, cond: int, speed: int) -> str:
    return f"{cls}/{cond}/{CLASS_PREFIX[cls]}{cond}_{speed}.MAT"


def probe(prefix: str, url: str, timeout=(8, 20)) -> bool:
    """用 1 KB 的 Range 请求探测该前缀是否可用。"""
    try:
        r = requests.get(prefix + url, headers={"Range": "bytes=0-1023"},
                         timeout=timeout, stream=True)
        ok = r.status_code in (200, 206)
        if ok:
            for _ in r.iter_content(1024):
                break
        r.close()
        return ok
    except Exception:  # noqa: BLE001
        return False


def resolve_prefix(url: str, prefixes: List[str]) -> Optional[str]:
    for p in prefixes:
        if probe(p, url):
            print(f"  使用前缀: {p or '直连'}", flush=True)
            return p
    return None


def fetch_pointer(rel: str, prefixes: List[str], timeout: int = 60
                  ) -> Optional[Dict[str, object]]:
    url = f"{BASE_RAW}/{rel}"
    for p in prefixes:
        for _ in range(2):
            try:
                r = requests.get(p + url, timeout=timeout)
                r.raise_for_status()
                m_size = re.search(r"size (\d+)", r.text)
                m_oid = re.search(r"oid sha256:([0-9a-f]{64})", r.text)
                if m_size and m_oid:
                    return {"size": int(m_size.group(1)), "oid": m_oid.group(1)}
                return None
            except Exception as exc:  # noqa: BLE001
                print(f"  pointer 失败（{p or '直连'}）: {str(exc)[:60]}")
                time.sleep(1)
    return None


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Progress:
    def __init__(self, total: int) -> None:
        self.total = total
        self.done = 0
        self.lock = threading.Lock()
        self.t0 = time.time()
        self._stop = False

    def add(self, n: int) -> None:
        with self.lock:
            self.done += n

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        while not self._stop:
            time.sleep(10)
            with self.lock:
                d = self.done
            el = max(time.time() - self.t0, 1e-6)
            speed = d / 2 ** 20 / el
            pct = 100 * d / self.total if self.total else 0
            eta = (self.total - d) / max(d / el, 1e-9) / 60
            print(f"  {d / 2 ** 20:.0f}/{self.total / 2 ** 20:.0f} MB "
                  f"({pct:.1f}%, {speed:.2f} MB/s, 剩余 {eta:.0f} 分钟)", flush=True)


def _fetch_range(url: str, dest: Path, start: int, end: int, prog: Progress,
                 stall: float = 45.0) -> int:
    """从 start 续传到 end，返回新写入的字节数；短读抛异常。"""
    pos = start
    headers = {"Range": f"bytes={pos}-{end}"}
    with requests.get(url, headers=headers, stream=True, timeout=(15, stall)) as r:
        if r.status_code != 206:
            raise IOError(f"服务器未返回 206（{r.status_code}）")
        last = time.time()
        with open(dest, "r+b") as f:
            f.seek(pos)
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    if time.time() - last > stall:
                        raise IOError("数据停滞")
                    continue
                f.write(chunk)
                pos += len(chunk)
                prog.add(len(chunk))
                last = time.time()
                if pos > end:
                    break
    if pos != end + 1:
        raise IOError(f"短读 {pos} != {end + 1}")
    return pos - start


def download_chunk(url: str, dest: Path, start: int, end: int, prog: Progress,
                   retries: int = 4, min_split: int = 1 << 20) -> int:
    """下载 [start, end]；失败时二分退化成更小的 Range，避免单连接卡死拖垮整块。"""
    stack = [(start, end)]
    written = 0
    while stack:
        s, e = stack.pop()
        pos = s
        for attempt in range(retries):
            try:
                written += _fetch_range(url, dest, pos, e, prog)
                pos = e + 1
                break
            except Exception as exc:  # noqa: BLE001
                print(f"    块 {s}-{e} 第 {attempt + 1} 次失败: {str(exc)[:60]}", flush=True)
                if e - s >= min_split and attempt >= 1:
                    mid = (s + e) // 2
                    stack.append((mid + 1, e))
                    stack.append((s, mid))
                    pos = -1
                    break
                time.sleep(min(2 ** attempt, 8))
        else:
            raise IOError(f"块 {s}-{e} 重试耗尽")
        if pos == -1:      # 已二分，下一轮处理子块
            continue
    return written


def download_file(rel: str, out_root: Path, threads: int = 8,
                  expected_size: Optional[int] = None,
                  expected_sha: Optional[str] = None,
                  prefixes: Optional[List[str]] = None) -> bool:
    dest = out_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    raw_url = f"{BASE_MEDIA}/{rel}"
    prefixes = prefixes or DEFAULT_PREFIXES

    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        if not expected_sha or sha256_of(dest) == expected_sha:
            print(f"  已存在且校验通过: {dest.name}")
            return True

    prefix = resolve_prefix(raw_url, prefixes)
    if prefix is None:
        print("  所有下载前缀均不可用（网络问题）")
        return False
    url = prefix + raw_url

    # 先探测大小
    if expected_size is None:
        with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True,
                          timeout=(30, 60)) as r:
            cr = r.headers.get("Content-Range", "")
            m = re.search(r"/(\d+)", cr)
            if not m:
                print("  无法获取文件大小")
                return False
            expected_size = int(m.group(1))
    total = int(expected_size)

    ranges = [(i, min(i + CHUNK - 1, total - 1)) for i in range(0, total, CHUNK)]
    # 预分配文件
    with open(tmp, "wb") as f:
        f.truncate(total)

    prog = Progress(total)
    th = threading.Thread(target=prog.run, daemon=True)
    th.start()
    try:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futs = [pool.submit(download_chunk, url, tmp, s, e, prog)
                    for s, e in ranges]
            for fu in as_completed(futs):
                fu.result()
    except Exception as exc:  # noqa: BLE001
        prog.stop()
        th.join(timeout=2)
        print(f"  下载失败: {exc}（.part 保留，可重跑）")
        return False
    finally:
        prog.stop()
        th.join(timeout=2)

    if tmp.stat().st_size != total:
        print(f"  大小不符: {tmp.stat().st_size} != {total}")
        return False
    if expected_sha and sha256_of(tmp) != expected_sha:
        print("  sha256 校验失败")
        return False
    tmp.replace(dest)
    print(f"  完成: {dest.name} ({dest.stat().st_size / 2 ** 20:.0f} MB)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wt_planetary")
    ap.add_argument("--classes", nargs="+", default=["healthy", "broken"],
                    choices=list(CLASS_PREFIX))
    ap.add_argument("--speeds", nargs="+", type=int, default=[20, 25])
    ap.add_argument("--conditions", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prefixes", nargs="+", default=DEFAULT_PREFIXES,
                    help="下载前缀，按顺序尝试；空字符串表示直连")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    prefixes: List[str] = args.prefixes

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    files: List[str] = [rel_path(c, cond, s) for c in args.classes
                        for cond in args.conditions for s in args.speeds]
    print(f"目标 {len(files)} 个文件 -> {out}")
    if args.list:
        for f in files:
            print("  " + f)
        return

    ok = 0
    for i, rel in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {rel}", flush=True)
        ptr = fetch_pointer(rel, prefixes)
        size = int(ptr["size"]) if ptr else None
        sha = str(ptr["oid"]) if ptr else None
        ok += int(download_file(rel, out, args.threads, size, sha, prefixes))
    print(f"\n完成 {ok}/{len(files)}")


if __name__ == "__main__":
    main()

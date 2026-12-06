"""把 pypdf 的纯 Python wheel 直接下载并解压到 .pylibs（绕过 pip 的临时目录限制）。"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / ".pylibs"
LIB.mkdir(exist_ok=True)


def wheel_url(pkg: str) -> str:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=30) as r:
        data = json.load(r)
    urls = [u for u in data["urls"] if u["filename"].endswith(".whl")]
    if not urls:
        raise SystemExit(f"{pkg} 没有 wheel")
    urls.sort(key=lambda u: u["filename"])
    return urls[-1]["url"]


def install(pkg: str) -> None:
    url = wheel_url(pkg)
    name = url.rsplit("/", 1)[-1]
    dst = ROOT / ".tmp" / name
    dst.parent.mkdir(exist_ok=True)
    print("下载", name)
    with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as f:
        f.write(r.read())
    with zipfile.ZipFile(dst) as z:
        z.extractall(LIB)
    print("解压到", LIB)


if __name__ == "__main__":
    for pkg in sys.argv[1:] or ["pypdf"]:
        install(pkg)

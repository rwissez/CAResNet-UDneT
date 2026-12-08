"""启动答辩展示前端。

    python showcase/run.py                  # http://localhost:8502
    python showcase/run.py --port 8600
    python showcase/run.py --host 0.0.0.0   # 同组同学在局域网内访问

首次运行会自动检查依赖与数据；缺什么会直接告诉你装什么。
"""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <repo>/showcase
ROOT = HERE.parent                              # <repo>

# 兼容仓库里自带的 .pylibs（本机做法）；没有就用系统环境
for p in (ROOT.parent / ".pylibs", ROOT / ".pylibs", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def die(msg: str, code: int = 2) -> None:
    print("\n" + "=" * 68)
    print(msg)
    print("=" * 68 + "\n")
    raise SystemExit(code)


def check_deps() -> None:
    required = [("streamlit", "streamlit"), ("numpy", "numpy"),
                ("pandas", "pandas"), ("matplotlib", "matplotlib")]
    missing = []
    for mod, pkg in required:
        try:
            __import__(mod)
        except Exception:
            missing.append(pkg)
    if missing:
        die(
            "缺少依赖：" + ", ".join(missing) + "\n\n"
            "在包的根目录执行：\n"
            "    python -m pip install -r requirements.txt\n\n"
            "网络慢可以用镜像：\n"
            "    python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple"
        )
    try:
        __import__("torch")
    except Exception:
        print("[提示] 没有装 torch：「在线诊断」页用不了，其余五个页面照常演示。")
        print("       需要时执行： python -m pip install torch "
              "--index-url https://download.pytorch.org/whl/cpu\n")


def ensure_data() -> None:
    if not (HERE / "data" / "defense.json").exists():
        print("[INFO] 未找到 data/defense.json，正在生成…")
        subprocess.run([sys.executable, str(HERE / "build_data.py")], check=False)
    if not (HERE / "assets" / "model" / "caresnet_ud_m5_best.pt").exists():
        print("[WARN] 缺少演示权重 showcase/assets/model/，在线诊断页将不可用。")
    if not (HERE / "assets" / "arch_final.png").exists():
        print("[INFO] 未找到架构图，正在生成…")
        subprocess.run([sys.executable, str(HERE / "make_figs.py")], check=False)


def free_port(host: str, start: int, tries: int = 20) -> int:
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host if host != "0.0.0.0" else "127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8502)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 允许局域网访问（答辩时投屏/同学自己点）")
    ap.add_argument("--no-check", action="store_true", help="跳过依赖检查")
    args = ap.parse_args()

    if not args.no_check:
        check_deps()
    ensure_data()

    port = free_port(args.host, args.port)
    if port != args.port:
        print(f"[INFO] {args.port} 被占用，改用 {port}")

    from streamlit.web import cli as stcli

    url_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"\n  答辩展示前端： http://{url_host}:{port}\n")
    sys.argv = [
        "streamlit", "run", str(HERE / "app.py"),
        "--server.port", str(port),
        "--server.address", args.host,
        "--server.headless", "true",
        "--global.developmentMode", "false",
        "--browser.gatherUsageStats", "false",
        "--theme.base", "light",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()

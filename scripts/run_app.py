"""启动诊断平台（Streamlit），无需手动设置 PYTHONPATH。

    python scripts/run_app.py            # 默认 http://localhost:8501
    python scripts/run_app.py --port 8600
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--address", default="0.0.0.0")
    args = ap.parse_args()

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit", "run", str(ROOT / "app.py"),
        "--server.port", str(args.port),
        "--server.address", args.address,
        "--server.headless", "true",
        "--global.developmentMode", "false",
        "--browser.gatherUsageStats", "false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()

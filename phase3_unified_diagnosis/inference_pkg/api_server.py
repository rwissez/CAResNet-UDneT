"""Optional lightweight HTTP JSON service wrapping WindGearDiagnosticEngine (decoupled from presentation)."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .engine import WindGearDiagnosticEngine


def create_server(bundle_dir: Path, host: str = "127.0.0.1", port: int = 8765, device: str = "auto") -> ThreadingHTTPServer:
    engine = WindGearDiagnosticEngine(bundle_dir, device=device)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, {"status": "ok", "model_id": engine.model_cfg["model_id"], "device": str(engine.device)})
            elif self.path == "/schema":
                self._send(200, json.loads((engine.bundle_dir / "schema_v1.json").read_text(encoding="utf-8")))
            else:
                self._send(404, {"error": "unknown endpoint"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/diagnose":
                self._send(404, {"error": "unknown endpoint"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                rep = engine.diagnose_file(
                    payload["file_path"],
                    speed_hz=float(payload["speed_hz"]),
                    sample_rate=payload.get("sample_rate"),
                    m_samples=int(payload.get("m_samples", 128)),
                    seed=int(payload.get("seed", 0)),
                )
                self._send(200, rep.to_dict())
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)

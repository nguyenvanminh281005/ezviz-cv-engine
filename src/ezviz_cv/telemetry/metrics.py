"""Lightweight Prometheus `/metrics` & live MJPEG `/stream` HTTP server."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np


class TelemetryHTTPServer:
    """Zero-dependency HTTP server exposing Prometheus metrics, live MJPEG, snapshot, and PTZ control.

    Endpoints:
      - `GET /metrics`   : Prometheus text exposition format
      - `GET /stream`    : Multipart MJPEG annotated preview stream
      - `GET /snapshot`  : Latest single JPEG frame
      - `GET /health`    : Simple 200 OK JSON health check
      - `GET /ptz/*` and `POST /ptz/*` : Optional live PTZ control handler
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9108) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._gauges: dict[str, float] = {}
        self._counters: dict[str, int] = {}
        self._latest_jpeg: bytes | None = None
        self._frame_cond = threading.Condition()
        self._frame_seq = 0
        self._ptz_handler: Callable[[str, str, dict[str, Any]], tuple[int, dict[str, Any]]] | None = None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def set_ptz_handler(
        self, handler: Callable[[str, str, dict[str, Any]], tuple[int, dict[str, Any]]]
    ) -> None:
        self._ptz_handler = handler

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = float(value)

    def inc_counter(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + delta

    def update_preview_frame(self, frame_bgr: np.ndarray, jpeg_quality: int = 75) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            return
        with self._frame_cond:
            self._latest_jpeg = buf.tobytes()
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            for k, v in sorted(self._gauges.items()):
                lines.append(f"# TYPE {k} gauge")
                lines.append(f"{k} {v:.4f}")
            for k, v in sorted(self._counters.items()):
                lines.append(f"# TYPE {k} counter")
                lines.append(f"{k} {v}")
        return "\n".join(lines) + "\n"

    def start(self) -> "TelemetryHTTPServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/metrics":
                    body = parent.render_prometheus().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/health":
                    self._send_json(200, {"status": "ok"})
                elif path == "/snapshot":
                    with parent._frame_cond:
                        jpg = parent._latest_jpeg
                    if jpg is None:
                        self._send_json(503, {"error": "no_frame_yet"})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                elif path.startswith("/ptz/") or path in ("/zones", "/occupancy"):
                    if parent._ptz_handler is None:
                        self._send_json(503, {"available": False, "error": "control_not_initialized"})
                        return
                    status, resp = parent._ptz_handler("GET", path, {})
                    self._send_json(status, resp)
                elif path == "/stream":
                    self.send_response(200)
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                    )
                    self.end_headers()
                    last_seq = -1
                    try:
                        while True:
                            with parent._frame_cond:
                                parent._frame_cond.wait_for(
                                    lambda: parent._frame_seq != last_seq, timeout=2.0
                                )
                                jpg = parent._latest_jpeg
                                last_seq = parent._frame_seq
                            if jpg is None:
                                continue
                            header = (
                                b"--frame\r\nContent-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    self.send_response(404)
                    self.end_headers()

            def _handle_json_mutation(self, method: str) -> None:
                path = self.path.split("?", 1)[0]
                if not (path.startswith("/ptz/") or path in ("/zones", "/occupancy")):
                    self.send_response(404)
                    self.end_headers()
                    return
                if parent._ptz_handler is None:
                    self._send_json(503, {"available": False, "error": "control_not_initialized"})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except Exception:
                    self._send_json(400, {"error": "invalid_json"})
                    return
                status, resp = parent._ptz_handler(method, path, data if isinstance(data, dict) else {})
                self._send_json(status, resp)

            def do_POST(self) -> None:
                self._handle_json_mutation("POST")

            def do_PUT(self) -> None:
                self._handle_json_mutation("PUT")

        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="telemetry-http", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

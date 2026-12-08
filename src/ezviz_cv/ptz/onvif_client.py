"""Thread-safe local ONVIF PTZ client for EZVIZ CS-TY1 3MP.

Executes ONVIF SOAP RPCs on a dedicated background worker thread so ~70-140ms
network calls never block the real-time TensorRT CV pipeline. Includes an
automatic idle watchdog that sends Stop if commands cease unexpectedly.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PTZCommand:
    kind: str  # "move" | "stop" | "pulse" | "goto_preset"
    vx: float = 0.0
    vy: float = 0.0
    pulse_sec: float = 0.0
    preset_token: str = "1"


class ONVIFPTZClient:
    """Async-safe local ONVIF PTZ controller with RPC latency instrumentation."""

    def __init__(
        self,
        ip: str,
        user: str,
        password: str,
        port: int = 80,
        profile_token: str = "Profile_1",
        idle_stop_sec: float = 1.0,
    ) -> None:
        self.ip = ip
        self.user = user
        self.password = password
        self.port = port
        self.profile_token = profile_token
        self.idle_stop_sec = idle_stop_sec

        self._ptz: Any = None
        self._connected = False
        self._moving = False
        self._last_move_ts = 0.0

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending_cmd: PTZCommand | None = None
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self.move_rpc_ms_history: list[float] = []
        self.stop_rpc_ms_history: list[float] = []

    def connect(self) -> "ONVIFPTZClient":
        import onvif
        from onvif import ONVIFCamera

        wsdl_dir = Path(onvif.__file__).resolve().parent.parent / "wsdl"
        if wsdl_dir.is_dir():
            cam = ONVIFCamera(
                self.ip, self.port, self.user, self.password, wsdl_dir=str(wsdl_dir)
            )
        else:
            cam = ONVIFCamera(self.ip, self.port, self.user, self.password)
        self._ptz = cam.create_ptz_service()
        self._connected = True
        return self

    def start_async(self) -> "ONVIFPTZClient":
        if not self._connected:
            self.connect()
        if self._worker is not None and self._worker.is_alive():
            return self
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop, name="onvif-ptz-worker", daemon=True
        )
        self._worker.start()
        return self

    def close(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._pending_cmd = None
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=3.0)
            self._worker = None
        if self._connected:
            try:
                self.stop_sync()
            except Exception:
                pass
            self._connected = False

    # --- Synchronous RPCs (used by benchmarks and internal worker) ---

    def move_sync(self, vx: float, vy: float) -> float:
        """Send ContinuousMove synchronously and return RPC round-trip ms."""
        if not self._connected:
            self.connect()
        vx = float(max(-1.0, min(1.0, vx)))
        vy = float(max(-1.0, min(1.0, vy)))
        t0 = time.perf_counter()
        self._ptz.ContinuousMove(
            {
                "ProfileToken": self.profile_token,
                "Velocity": {"PanTilt": {"x": vx, "y": vy}},
            }
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._moving = True
        self._last_move_ts = time.monotonic()
        self.move_rpc_ms_history.append(dt_ms)
        return dt_ms

    def stop_sync(self) -> float:
        """Send PTZ Stop synchronously and return RPC round-trip ms."""
        if not self._connected:
            return 0.0
        t0 = time.perf_counter()
        self._ptz.Stop({"ProfileToken": self.profile_token, "PanTilt": True, "Zoom": False})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._moving = False
        self.stop_rpc_ms_history.append(dt_ms)
        return dt_ms

    def get_presets_sync(self) -> list[dict[str, str]]:
        """List saved hardware ONVIF presets on the camera."""
        if not self._connected:
            self.connect()
        presets = self._ptz.GetPresets({"ProfileToken": self.profile_token}) or []
        return [
            {"token": str(getattr(p, "token", "")), "name": str(getattr(p, "Name", "") or "")}
            for p in presets
        ]

    def ensure_home_preset_sync(self, preset_name: str = "sentinel_home", force_save: bool = False) -> str:
        """Return existing home preset token, or save the current angle as the home preset."""
        if not self._connected:
            self.connect()
        existing = self.get_presets_sync()
        existing_tok: str | None = None
        for p in existing:
            if p["name"] == preset_name and p["token"]:
                existing_tok = p["token"]
                break
        if existing_tok and not force_save:
            return existing_tok

        req: dict[str, Any] = {"ProfileToken": self.profile_token, "PresetName": preset_name}
        if existing_tok:
            req["PresetToken"] = existing_tok
        tok = self._ptz.SetPreset(req)
        try:
            self._ptz.SetHomePosition({"ProfileToken": self.profile_token})
        except Exception:
            pass
        return str(tok or existing_tok or "1")

    def goto_preset_sync(self, preset_token: str = "1") -> float:
        """Return camera to a saved ONVIF hardware preset (zero-drift home return)."""
        if not self._connected:
            self.connect()
        t0 = time.perf_counter()
        self._ptz.GotoPreset({"ProfileToken": self.profile_token, "PresetToken": str(preset_token)})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._moving = False
        return dt_ms

    # --- Non-blocking async queue (coalesces latest command, never blocks CV) ---

    def send_move(self, vx: float, vy: float, pulse_sec: float = 0.0) -> None:
        kind = "pulse" if pulse_sec > 0.0 else "move"
        with self._cond:
            self._pending_cmd = PTZCommand(kind=kind, vx=vx, vy=vy, pulse_sec=pulse_sec)
            self._cond.notify()

    def send_stop(self) -> None:
        with self._cond:
            self._pending_cmd = PTZCommand(kind="stop")
            self._cond.notify()

    def send_goto_preset(self, preset_token: str = "1") -> None:
        with self._cond:
            self._pending_cmd = PTZCommand(kind="goto_preset", preset_token=str(preset_token))
            self._cond.notify()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            cmd: PTZCommand | None = None
            with self._cond:
                if self._pending_cmd is None:
                    self._cond.wait(timeout=0.2)
                if self._pending_cmd is not None:
                    cmd = self._pending_cmd
                    self._pending_cmd = None

            if self._stop_event.is_set():
                break

            if cmd is not None:
                try:
                    if cmd.kind == "stop":
                        if self._moving:
                            self.stop_sync()
                    elif cmd.kind == "move":
                        self.move_sync(cmd.vx, cmd.vy)
                    elif cmd.kind == "pulse":
                        self.move_sync(cmd.vx, cmd.vy)
                        self._stop_event.wait(cmd.pulse_sec)
                        self.stop_sync()
                    elif cmd.kind == "goto_preset":
                        if self._moving:
                            self.stop_sync()
                        self.goto_preset_sync(cmd.preset_token)
                except Exception as exc:
                    logger.warning("ONVIF PTZ RPC error: %s", exc)
            elif self._moving and (time.monotonic() - self._last_move_ts) >= self.idle_stop_sec:
                # Safety watchdog: auto-stop if stream/tracker went silent
                try:
                    self.stop_sync()
                except Exception as exc:
                    logger.warning("ONVIF PTZ watchdog stop error: %s", exc)

    def __enter__(self) -> "ONVIFPTZClient":
        return self.start_async()

    def __exit__(self, *args: object) -> None:
        self.close()

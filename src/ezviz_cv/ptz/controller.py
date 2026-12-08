"""Dead-zone damped PD controller for Active PTZ Target Auto-Tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ezviz_cv.tracking.bytetrack import Track


@dataclass
class PTZControlConfig:
    target_labels: tuple[str, ...] = ("person",)
    deadzone_x: float = 0.12  # normalized half-width (±12% of frame half-width)
    deadzone_y: float = 0.15  # normalized half-height
    kp_x: float = 0.55
    kd_x: float = 0.08
    kp_y: float = 0.40
    kd_y: float = 0.06
    max_speed_x: float = 0.45
    max_speed_y: float = 0.30
    min_speed: float = 0.08
    invert_pan: bool = False
    invert_tilt: bool = True  # image y increases downward; ONVIF tilt +y moves up
    min_cmd_interval_sec: float = 0.25
    unlock_grace_sec: float = 1.5
    pulse_sec: float = 0.30  # >0 uses pulse-and-settle; 0.0 uses continuous velocity tracking
    single_axis_only: bool = True  # EZVIZ CS-TY1 firmware silently ignores simultaneous Pan+Tilt!
    lead_frames: float = 3.0  # Velocity lead compensation (~200ms @ 15fps) against RTSP lag
    return_home_after_sec: float = 8.0  # >0 auto-returns camera to home preset after target leaves frame


@dataclass
class PTZControlDecision:
    action: str  # "move" | "stop" | "hold" | "return_home"
    vx: float
    vy: float
    err_x: float
    err_y: float
    locked_track_id: int | None
    in_deadzone: bool


class PTZTrackingController:
    """Sticky-target PD controller with dead-zone and rate limiting."""

    def __init__(self, config: PTZControlConfig | None = None) -> None:
        self.cfg = config or PTZControlConfig()
        self._locked_id: int | None = None
        self._last_seen_locked_ts: float = 0.0
        self._prev_err: tuple[float, float] | None = None
        self._prev_ts: float | None = None
        self._last_cmd_ts: float = -1e9
        self._is_moving: bool = False
        self._moved_from_home: bool = False
        self._last_activity_ts: float = 0.0

    @property
    def locked_track_id(self) -> int | None:
        return self._locked_id

    def reset(self) -> None:
        self._locked_id = None
        self._prev_err = None
        self._prev_ts = None
        self._is_moving = False
        self._moved_from_home = False
        self._last_activity_ts = 0.0

    def select_target(self, tracks: Sequence[Track], timestamp: float) -> Track | None:
        candidates = [
            t
            for t in tracks
            if (not self.cfg.target_labels or t.label in self.cfg.target_labels)
        ]
        if not candidates:
            if (
                self._locked_id is not None
                and (timestamp - self._last_seen_locked_ts) > self.cfg.unlock_grace_sec
            ):
                self._locked_id = None
            return None

        # Keep existing locked target if visible
        if self._locked_id is not None:
            for tr in candidates:
                if tr.track_id == self._locked_id:
                    self._last_seen_locked_ts = timestamp
                    return tr
            # Wait briefly before switching target in case of brief occlusion
            if (timestamp - self._last_seen_locked_ts) <= self.cfg.unlock_grace_sec:
                return None

        # Acquire highest-area (closest/most prominent) target
        def _area(tr: Track) -> float:
            return max(0.0, tr.xyxy[2] - tr.xyxy[0]) * max(0.0, tr.xyxy[3] - tr.xyxy[1])

        best = max(candidates, key=_area)
        self._locked_id = best.track_id
        self._last_seen_locked_ts = timestamp
        self._prev_err = None
        return best

    def compute(
        self,
        tracks: Sequence[Track],
        frame_wh: tuple[int, int],
        timestamp: float,
    ) -> PTZControlDecision:
        target = self.select_target(tracks, timestamp)
        if target is None:
            self._prev_err = None
            self._prev_ts = None
            if self._is_moving:
                self._is_moving = False
                return PTZControlDecision("stop", 0.0, 0.0, 0.0, 0.0, self._locked_id, True)
            if (
                self.cfg.return_home_after_sec > 0.0
                and self._moved_from_home
                and self._last_activity_ts > 0.0
                and (timestamp - self._last_activity_ts) >= self.cfg.return_home_after_sec
            ):
                self._moved_from_home = False
                self._last_cmd_ts = timestamp
                return PTZControlDecision("return_home", 0.0, 0.0, 0.0, 0.0, None, True)
            return PTZControlDecision("hold", 0.0, 0.0, 0.0, 0.0, self._locked_id, True)

        self._last_activity_ts = timestamp

        w, h = frame_wh
        cx, _ = target.centroid
        # Track upper torso slightly better than full-body bottom for standing people
        target_cy = target.xyxy[1] + 0.38 * (target.xyxy[3] - target.xyxy[1])
        # Lead compensation using ByteTrack velocity to counter camera encoder latency
        if self.cfg.lead_frames > 0.0:
            vx_px = 0.5 * (target.velocity[0] + target.velocity[2])
            vy_px = 0.5 * (target.velocity[1] + target.velocity[3])
            cx = max(0.0, min(float(w), cx + vx_px * self.cfg.lead_frames))
            target_cy = max(0.0, min(float(h), target_cy + vy_px * self.cfg.lead_frames))
        err_x = (cx - 0.5 * w) / max(0.5 * w, 1.0)
        err_y = (target_cy - 0.5 * h) / max(0.5 * h, 1.0)

        in_dz = abs(err_x) <= self.cfg.deadzone_x and abs(err_y) <= self.cfg.deadzone_y
        if in_dz:
            self._prev_err = (err_x, err_y)
            self._prev_ts = timestamp
            if self._is_moving:
                self._is_moving = False
                self._last_cmd_ts = timestamp
                return PTZControlDecision("stop", 0.0, 0.0, err_x, err_y, target.track_id, True)
            return PTZControlDecision("hold", 0.0, 0.0, err_x, err_y, target.track_id, True)

        # Rate-limit outgoing PTZ move commands
        if (timestamp - self._last_cmd_ts) < self.cfg.min_cmd_interval_sec:
            return PTZControlDecision("hold", 0.0, 0.0, err_x, err_y, target.track_id, False)

        # Derivative term
        dex, dey = 0.0, 0.0
        if self._prev_err is not None and self._prev_ts is not None:
            dt = max(timestamp - self._prev_ts, 1e-3)
            dex = (err_x - self._prev_err[0]) / dt
            dey = (err_y - self._prev_err[1]) / dt
        self._prev_err = (err_x, err_y)
        self._prev_ts = timestamp

        ux = 0.0 if abs(err_x) <= self.cfg.deadzone_x else (self.cfg.kp_x * err_x + self.cfg.kd_x * dex)
        uy = 0.0 if abs(err_y) <= self.cfg.deadzone_y else (self.cfg.kp_y * err_y + self.cfg.kd_y * dey)

        if self.cfg.invert_pan:
            ux = -ux
        if self.cfg.invert_tilt:
            uy = -uy

        vx = self._clamp_speed(ux, self.cfg.max_speed_x)
        vy = self._clamp_speed(uy, self.cfg.max_speed_y)

        # EZVIZ CS-TY1 silently ignores diagonal (vx != 0 and vy != 0) ONVIF commands;
        # drive the dominant-error axis strictly one axis at a time.
        if self.cfg.single_axis_only and vx != 0.0 and vy != 0.0:
            if abs(err_x) >= abs(err_y):
                vy = 0.0
            else:
                vx = 0.0

        if vx == 0.0 and vy == 0.0:
            if self._is_moving:
                self._is_moving = False
                self._last_cmd_ts = timestamp
                return PTZControlDecision("stop", 0.0, 0.0, err_x, err_y, target.track_id, True)
            return PTZControlDecision("hold", 0.0, 0.0, err_x, err_y, target.track_id, True)

        self._last_cmd_ts = timestamp
        self._is_moving = self.cfg.pulse_sec <= 0.0
        self._moved_from_home = True
        return PTZControlDecision("move", round(vx, 3), round(vy, 3), err_x, err_y, target.track_id, False)

    def _clamp_speed(self, u: float, max_v: float) -> float:
        if abs(u) < 1e-4:
            return 0.0
        sign = 1.0 if u > 0 else -1.0
        mag = min(max_v, max(self.cfg.min_speed, abs(u)))
        return sign * mag

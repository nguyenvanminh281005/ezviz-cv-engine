"""Unit tests for Phase 4 Active PTZ dead-zone PD controller and target locking."""

from __future__ import annotations

from ezviz_cv.ptz import PTZControlConfig, PTZTrackingController
from ezviz_cv.tracking import Track


def _make_track(tid: int, cx: float, cy: float, w: float = 80.0, h: float = 160.0, label: str = "person") -> Track:
    return Track(
        track_id=tid,
        xyxy=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
        conf=0.9,
        class_id=0,
        label=label,
    )


def test_ptz_deadzone_holds_still_when_target_centered() -> None:
    ctrl = PTZTrackingController(PTZControlConfig(deadzone_x=0.12, deadzone_y=0.15))
    # Target near center of 640x360 frame
    tr = _make_track(1, cx=325.0, cy=195.0)
    dec = ctrl.compute([tr], (640, 360), timestamp=1.0)
    assert dec.in_deadzone is True
    assert dec.action == "hold"
    assert dec.vx == 0.0 and dec.vy == 0.0


def test_ptz_moves_toward_offcenter_target_and_respects_rate_limit() -> None:
    cfg = PTZControlConfig(
        deadzone_x=0.12,
        deadzone_y=0.15,
        min_cmd_interval_sec=0.25,
        pulse_sec=0.0,
        invert_pan=False,
        invert_tilt=True,
        single_axis_only=True,
    )
    ctrl = PTZTrackingController(cfg)
    # Target far right (+x, err_x=+0.75) and slightly up -> dominant axis is Pan (+x), Tilt must be 0.0
    tr = _make_track(1, cx=560.0, cy=120.0)
    dec1 = ctrl.compute([tr], (640, 360), timestamp=1.0)
    assert dec1.action == "move"
    assert dec1.vx > 0.0
    assert dec1.vy == 0.0  # single-axis enforcement for EZVIZ CS-TY1 firmware

    # Immediate next call within min_cmd_interval_sec should hold (rate-limited)
    dec2 = ctrl.compute([tr], (640, 360), timestamp=1.1)
    assert dec2.action == "hold"

    # Once X is centered but Y is near top -> switches cleanly to Tilt (+y) with Pan=0.0
    tr_top = _make_track(1, cx=320.0, cy=60.0)
    dec_tilt = ctrl.compute([tr_top], (640, 360), timestamp=1.5)
    assert dec_tilt.action == "move"
    assert dec_tilt.vx == 0.0
    assert dec_tilt.vy > 0.0

    # Once target enters deadzone, emits stop
    tr_center = _make_track(1, cx=320.0, cy=195.0)
    dec3 = ctrl.compute([tr_center], (640, 360), timestamp=2.0)
    assert dec3.action == "stop"


def test_ptz_sticky_lock_and_grace_period_target_switch() -> None:
    ctrl = PTZTrackingController(PTZControlConfig(unlock_grace_sec=1.0))
    t1 = _make_track(10, cx=500.0, cy=180.0, w=100, h=200)
    t2 = _make_track(20, cx=120.0, cy=180.0, w=60, h=120)

    # Acquires larger track #10
    dec = ctrl.compute([t1, t2], (640, 360), timestamp=0.0)
    assert dec.locked_track_id == 10

    # Brief disappearance (< 1.0s): stays locked on #10 without jumping to #20
    dec_brief = ctrl.compute([t2], (640, 360), timestamp=0.5)
    assert dec_brief.locked_track_id == 10

    # Gone > 1.0s: switches cleanly to #20
    dec_switch = ctrl.compute([t2], (640, 360), timestamp=1.6)
    assert dec_switch.locked_track_id == 20



def test_ptz_auto_returns_home_after_target_leaves_frame() -> None:
    ctrl = PTZTrackingController(
        PTZControlConfig(pulse_sec=0.3, return_home_after_sec=5.0, unlock_grace_sec=1.0)
    )
    # 1. Target off-center triggers a move away from home
    tr = _make_track(1, cx=560.0, cy=180.0)
    dec_move = ctrl.compute([tr], (640, 360), timestamp=10.0)
    assert dec_move.action == "move"

    # 2. Target leaves frame: before 5.0s -> hold
    dec_wait = ctrl.compute([], (640, 360), timestamp=13.0)
    assert dec_wait.action == "hold"

    # 3. After >= 5.0s idle -> emits return_home ONCE
    dec_home = ctrl.compute([], (640, 360), timestamp=15.1)
    assert dec_home.action == "return_home"

    # 4. Subsequent idle frames stay in hold without spamming return_home
    dec_after = ctrl.compute([], (640, 360), timestamp=25.0)
    assert dec_after.action == "hold"

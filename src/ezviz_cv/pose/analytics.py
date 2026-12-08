"""Pose-based Fall Detection, Gesture Control, and Skeleton Overlay Renderer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from ezviz_cv.pose.types import (
    KP_LEFT_ELBOW,
    KP_LEFT_EYE,
    KP_LEFT_HIP,
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_ELBOW,
    KP_RIGHT_EYE,
    KP_RIGHT_HIP,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
    SKELETON_EDGES,
    PoseDetection,
    PoseEvent,
)


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def associate_poses_to_tracks(
    poses: Sequence[PoseDetection],
    tracks: Sequence[object],
    iou_thresh: float = 0.25,
) -> None:
    """Attach ByteTrack track_id onto matching PoseDetection objects in-place."""
    for idx, pose in enumerate(poses):
        best_id: int | None = None
        best_iou = iou_thresh
        for tr in tracks:
            xyxy = getattr(tr, "xyxy", None)
            tid = getattr(tr, "track_id", None)
            if xyxy is None or tid is None:
                continue
            ov = _iou(pose.xyxy, xyxy)
            if ov >= best_iou:
                best_iou = ov
                best_id = int(tid)
        pose.track_id = best_id if best_id is not None else -(idx + 1)


@dataclass
class FallDetectorConfig:
    torso_angle_deg_thresh: float = 52.0  # >= 52 deg from vertical -> horizontal torso
    aspect_ratio_thresh: float = 1.20  # bbox w/h >= 1.20 corroborates lying posture
    upright_reset_angle_deg: float = 35.0
    drop_ratio_thresh: float = 0.20  # vertical drop >= 20% of standing height boosts confidence
    confirm_sec: float = 2.0  # sustained lying duration before firing alarm (avoids bending FPs)
    fast_confirm_sec: float = 1.2  # shorter confirmation when a rapid downward drop was observed
    cooldown_sec: float = 15.0
    history_sec: float = 2.5


@dataclass
class _FallTrackState:
    hip_y_history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))
    max_standing_height: float = 0.0
    lying_since_ts: float | None = None
    rapid_drop_seen_ts: float = -1e9
    last_alert_ts: float = -1e9
    last_seen_ts: float = 0.0


class FallDetector:
    """Multi-cue temporal fall detector using torso angle, bbox aspect ratio, and drop velocity."""

    def __init__(self, config: FallDetectorConfig | None = None) -> None:
        self.cfg = config or FallDetectorConfig()
        self._states: dict[int, _FallTrackState] = {}

    def reset(self) -> None:
        self._states.clear()

    def update(self, poses: Sequence[PoseDetection], timestamp: float) -> list[PoseEvent]:
        events: list[PoseEvent] = []
        seen_ids: set[int] = set()

        for idx, pose in enumerate(poses):
            tid = pose.track_id if pose.track_id is not None else (idx + 1)
            seen_ids.add(tid)
            st = self._states.setdefault(tid, _FallTrackState())
            st.last_seen_ts = timestamp

            angle = pose.torso_angle_deg
            ar = pose.aspect_ratio
            hip = pose.hip_mid
            cy = hip[1] if hip is not None else 0.5 * (pose.xyxy[1] + pose.xyxy[3])

            # Track standing height baseline when upright
            if angle is not None and angle < self.cfg.upright_reset_angle_deg and ar < 0.95:
                st.max_standing_height = max(st.max_standing_height, pose.height)

            # Record vertical center trajectory to detect rapid downward drop
            st.hip_y_history.append((timestamp, cy))
            while st.hip_y_history and (timestamp - st.hip_y_history[0][0]) > self.cfg.history_sec:
                st.hip_y_history.popleft()

            ref_h = max(st.max_standing_height, pose.height, 1.0)
            if len(st.hip_y_history) >= 2:
                min_y_recent = min(y for _, y in st.hip_y_history)
                if (cy - min_y_recent) >= self.cfg.drop_ratio_thresh * ref_h:
                    st.rapid_drop_seen_ts = timestamp

            # Horizontal posture test: strong torso angle OR (aspect ratio + corroborating angle/missing upright)
            is_horizontal = False
            if angle is not None:
                is_horizontal = (angle >= self.cfg.torso_angle_deg_thresh) or (
                    ar >= self.cfg.aspect_ratio_thresh and angle >= 42.0
                )
            else:
                is_horizontal = ar >= (self.cfg.aspect_ratio_thresh + 0.15)

            if is_horizontal:
                if st.lying_since_ts is None:
                    st.lying_since_ts = timestamp
                still_sec = timestamp - st.lying_since_ts
                had_drop = (timestamp - st.rapid_drop_seen_ts) <= 4.0
                req_sec = self.cfg.fast_confirm_sec if had_drop else self.cfg.confirm_sec
                if still_sec >= req_sec and (timestamp - st.last_alert_ts) >= self.cfg.cooldown_sec:
                    st.last_alert_ts = timestamp
                    events.append(
                        PoseEvent(
                            event_type="fall_detected",
                            track_id=tid,
                            timestamp=timestamp,
                            confidence=round(pose.conf, 3),
                            xyxy=pose.xyxy,
                            details={
                                "torso_angle_deg": round(angle, 1) if angle is not None else None,
                                "aspect_ratio": round(ar, 2),
                                "sustained_sec": round(still_sec, 2),
                                "rapid_drop_detected": had_drop,
                            },
                        )
                    )
            else:
                if angle is None or angle < self.cfg.upright_reset_angle_deg:
                    st.lying_since_ts = None

        # Prune vanished tracks after 10s
        for tid in list(self._states.keys()):
            if tid not in seen_ids and (timestamp - self._states[tid].last_seen_ts) > 10.0:
                self._states.pop(tid, None)

        return events


@dataclass
class GestureConfig:
    hold_sec: float = 1.0  # gesture must be held continuously for >= 1.0s
    cooldown_sec: float = 4.0
    min_kpt_conf: float = 0.40
    margin_ratio: float = 0.12  # wrist must be above head/shoulder reference by margin * torso_height


@dataclass
class _GestureState:
    active_gesture: str | None = None
    held_since_ts: float = 0.0
    last_fired_ts: dict[str, float] = field(default_factory=dict)
    last_seen_ts: float = 0.0


class GestureRecognizer:
    """Hands-free pose gesture controller for live PTZ and snapshot actions.

    Recognized sustained gestures:
      - ``gesture_both_hands_up`` : both wrists raised above head/eyes -> toggle PTZ auto-track
      - ``gesture_right_hand_up`` : right wrist raised high, left down -> return PTZ to Home
      - ``gesture_left_hand_up``  : left wrist raised high, right down -> trigger snapshot/clip
    """

    def __init__(self, config: GestureConfig | None = None) -> None:
        self.cfg = config or GestureConfig()
        self._states: dict[int, _GestureState] = {}

    def reset(self) -> None:
        self._states.clear()

    def _classify_frame_gesture(self, pose: PoseDetection) -> str | None:
        mc = self.cfg.min_kpt_conf
        l_sh = pose.keypoint(KP_LEFT_SHOULDER, mc)
        r_sh = pose.keypoint(KP_RIGHT_SHOULDER, mc)
        l_wr = pose.keypoint(KP_LEFT_WRIST, mc)
        r_wr = pose.keypoint(KP_RIGHT_WRIST, mc)
        l_el = pose.keypoint(KP_LEFT_ELBOW, mc)
        r_el = pose.keypoint(KP_RIGHT_ELBOW, mc)

        if l_sh is None and r_sh is None:
            return None

        # Vertical reference line: head (nose/eyes) if visible, otherwise shoulder line
        head_pts = [
            p
            for p in (
                pose.keypoint(KP_NOSE, mc),
                pose.keypoint(KP_LEFT_EYE, mc),
                pose.keypoint(KP_RIGHT_EYE, mc),
            )
            if p is not None
        ]
        sh_y = float(np.mean([p[1] for p in (l_sh, r_sh) if p is not None]))
        head_y = float(np.mean([p[1] for p in head_pts])) if head_pts else sh_y

        # Scale margin to torso height so thresholds work at any distance from camera
        hip = pose.hip_mid
        torso_h = max(abs(hip[1] - sh_y), 30.0) if hip is not None else max(0.32 * pose.height, 30.0)
        raise_line_y = head_y - self.cfg.margin_ratio * torso_h
        down_line_y = sh_y + 0.05 * torso_h

        def _is_raised(wr: tuple[float, float] | None, el: tuple[float, float] | None) -> bool:
            if wr is None:
                return False
            # Remember image y increases downward: smaller y = higher!
            wrist_high = wr[1] <= raise_line_y
            elbow_ok = (el is None) or (wr[1] < el[1])
            return wrist_high and elbow_ok

        def _is_down(wr: tuple[float, float] | None) -> bool:
            return wr is None or wr[1] >= down_line_y

        left_up = _is_raised(l_wr, l_el)
        right_up = _is_raised(r_wr, r_el)

        if left_up and right_up:
            return "gesture_both_hands_up"
        if right_up and _is_down(l_wr):
            return "gesture_right_hand_up"
        if left_up and _is_down(r_wr):
            return "gesture_left_hand_up"
        return None

    def update(self, poses: Sequence[PoseDetection], timestamp: float) -> list[PoseEvent]:
        events: list[PoseEvent] = []
        seen_ids: set[int] = set()

        for idx, pose in enumerate(poses):
            tid = pose.track_id if pose.track_id is not None else (idx + 1)
            seen_ids.add(tid)
            st = self._states.setdefault(tid, _GestureState())
            st.last_seen_ts = timestamp

            gest = self._classify_frame_gesture(pose)
            if gest is None:
                st.active_gesture = None
                continue

            if gest != st.active_gesture:
                st.active_gesture = gest
                st.held_since_ts = timestamp
                continue

            held_sec = timestamp - st.held_since_ts
            last_fired = st.last_fired_ts.get(gest, -1e9)
            if held_sec >= self.cfg.hold_sec and (timestamp - last_fired) >= self.cfg.cooldown_sec:
                st.last_fired_ts[gest] = timestamp
                events.append(
                    PoseEvent(
                        event_type=gest,
                        track_id=tid,
                        timestamp=timestamp,
                        confidence=round(pose.conf, 3),
                        xyxy=pose.xyxy,
                        details={"hold_sec": round(held_sec, 2)},
                    )
                )

        for tid in list(self._states.keys()):
            if tid not in seen_ids and (timestamp - self._states[tid].last_seen_ts) > 10.0:
                self._states.pop(tid, None)

        return events


def render_pose_overlay(
    frame_bgr: np.ndarray,
    poses: Sequence[PoseDetection],
    events: Sequence[PoseEvent] = (),
    min_kpt_conf: float = 0.35,
) -> np.ndarray:
    """Draw COCO-17 skeletons, torso angles, and fall/gesture alert banners."""
    vis = frame_bgr.copy()
    fall_ids = {ev.track_id for ev in events if ev.event_type == "fall_detected"}

    for pose in poses:
        is_fall = pose.track_id in fall_ids
        bone_color = (0, 0, 255) if is_fall else (0, 255, 255)
        kpt_color = (0, 60, 255) if is_fall else (255, 200, 0)

        for a, b in SKELETON_EDGES:
            pa = pose.keypoint(a, min_conf=min_kpt_conf)
            pb = pose.keypoint(b, min_conf=min_kpt_conf)
            if pa is not None and pb is not None:
                cv2.line(vis, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), bone_color, 2)

        for ki in range(pose.keypoints.shape[0]):
            pt = pose.keypoint(ki, min_conf=min_kpt_conf)
            if pt is not None:
                cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, kpt_color, -1)

        angle = pose.torso_angle_deg
        if angle is not None:
            x1, y1 = int(pose.xyxy[0]), int(pose.xyxy[3])
            txt = f"angle:{angle:.0f}deg"
            cv2.putText(
                vis,
                txt,
                (x1, min(vis.shape[0] - 8, y1 + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                bone_color,
                1,
                cv2.LINE_AA,
            )

    y_banner = 50
    for ev in events:
        if ev.event_type == "fall_detected":
            cv2.putText(
                vis,
                f"FALL DETECTED! (#{ev.track_id})",
                (10, y_banner),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            y_banner += 28
        elif ev.event_type.startswith("gesture_"):
            cv2.putText(
                vis,
                f"GESTURE: {ev.event_type.replace('gesture_', '').upper()}",
                (10, y_banner),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
            y_banner += 24

    return vis

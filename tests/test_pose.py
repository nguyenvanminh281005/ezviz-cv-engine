"""Unit tests for YOLO11-Pose decoding, Fall Detection, and Gesture Control."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ezviz_cv.pose import (
    FallDetector,
    FallDetectorConfig,
    GestureConfig,
    GestureRecognizer,
    PoseDetection,
    PoseDetector,
    postprocess_yolo_pose,
    render_pose_overlay,
)
from ezviz_cv.pose.types import (
    KP_LEFT_ANKLE,
    KP_LEFT_ELBOW,
    KP_LEFT_EYE,
    KP_LEFT_HIP,
    KP_LEFT_KNEE,
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_ANKLE,
    KP_RIGHT_ELBOW,
    KP_RIGHT_EYE,
    KP_RIGHT_HIP,
    KP_RIGHT_KNEE,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
)


def _make_standing_pose(
    cx: float = 320.0,
    top_y: float = 100.0,
    height: float = 220.0,
    left_hand_up: bool = False,
    right_hand_up: bool = False,
    track_id: int = 1,
) -> PoseDetection:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 2] = 0.95
    head_y = top_y + 0.10 * height
    sh_y = top_y + 0.25 * height
    hip_y = top_y + 0.55 * height
    knee_y = top_y + 0.78 * height
    ankle_y = top_y + 0.96 * height

    kpts[KP_NOSE, :2] = (cx, head_y)
    kpts[KP_LEFT_EYE, :2] = (cx - 6, head_y - 4)
    kpts[KP_RIGHT_EYE, :2] = (cx + 6, head_y - 4)
    kpts[KP_LEFT_SHOULDER, :2] = (cx - 24, sh_y)
    kpts[KP_RIGHT_SHOULDER, :2] = (cx + 24, sh_y)
    kpts[KP_LEFT_HIP, :2] = (cx - 18, hip_y)
    kpts[KP_RIGHT_HIP, :2] = (cx + 18, hip_y)
    kpts[KP_LEFT_KNEE, :2] = (cx - 18, knee_y)
    kpts[KP_RIGHT_KNEE, :2] = (cx + 18, knee_y)
    kpts[KP_LEFT_ANKLE, :2] = (cx - 18, ankle_y)
    kpts[KP_RIGHT_ANKLE, :2] = (cx + 18, ankle_y)

    if left_hand_up:
        kpts[KP_LEFT_ELBOW, :2] = (cx - 32, head_y + 5)
        kpts[KP_LEFT_WRIST, :2] = (cx - 34, top_y - 18)
    else:
        kpts[KP_LEFT_ELBOW, :2] = (cx - 28, sh_y + 35)
        kpts[KP_LEFT_WRIST, :2] = (cx - 30, hip_y + 10)

    if right_hand_up:
        kpts[KP_RIGHT_ELBOW, :2] = (cx + 32, head_y + 5)
        kpts[KP_RIGHT_WRIST, :2] = (cx + 34, top_y - 18)
    else:
        kpts[KP_RIGHT_ELBOW, :2] = (cx + 28, sh_y + 35)
        kpts[KP_RIGHT_WRIST, :2] = (cx + 30, hip_y + 10)

    return PoseDetection(
        xyxy=(cx - 40, top_y, cx + 40, top_y + height),
        conf=0.90,
        keypoints=kpts,
        track_id=track_id,
    )


def _make_fallen_pose(cx: float = 320.0, floor_y: float = 310.0, track_id: int = 1) -> PoseDetection:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 2] = 0.90
    kpts[KP_NOSE, :2] = (cx - 85, floor_y - 10)
    kpts[KP_LEFT_SHOULDER, :2] = (cx - 55, floor_y - 12)
    kpts[KP_RIGHT_SHOULDER, :2] = (cx - 55, floor_y + 8)
    kpts[KP_LEFT_HIP, :2] = (cx + 15, floor_y - 6)
    kpts[KP_RIGHT_HIP, :2] = (cx + 15, floor_y + 10)
    kpts[KP_LEFT_KNEE, :2] = (cx + 55, floor_y - 4)
    kpts[KP_RIGHT_KNEE, :2] = (cx + 55, floor_y + 8)
    kpts[KP_LEFT_ANKLE, :2] = (cx + 95, floor_y)
    kpts[KP_RIGHT_ANKLE, :2] = (cx + 95, floor_y + 8)
    return PoseDetection(
        xyxy=(cx - 100, floor_y - 35, cx + 100, floor_y + 35),
        conf=0.88,
        keypoints=kpts,
        track_id=track_id,
    )


def test_postprocess_yolo_pose_decodes_bbox_and_keypoints() -> None:
    raw = torch.zeros((1, 56, 3), dtype=torch.float32)
    # Candidate 0: strong person centered at (320, 320), size (100, 200) in 640x640 letterboxed space
    raw[0, 0, 0] = 320.0
    raw[0, 1, 0] = 320.0
    raw[0, 2, 0] = 100.0
    raw[0, 3, 0] = 200.0
    raw[0, 4, 0] = 0.91
    # Nose keypoint at (320, 240) conf=0.95
    raw[0, 5, 0] = 320.0
    raw[0, 6, 0] = 240.0
    raw[0, 7, 0] = 0.95
    # Candidate 1: below threshold
    raw[0, 4, 1] = 0.10

    # Meta: ratio=0.5, pad=(0, 140), orig_hw=(720, 1280)
    metas = [(0.5, (0.0, 140.0), (720, 1280))]
    out = postprocess_yolo_pose(raw, metas, conf_thres=0.35)
    assert len(out) == 1
    assert len(out[0]) == 1
    pose = out[0][0]
    assert abs(pose.xyxy[0] - 540.0) < 1e-3  # (270 - 0)/0.5
    assert abs(pose.xyxy[1] - 160.0) < 1e-3  # (220 - 140)/0.5
    nose = pose.keypoint(KP_NOSE)
    assert nose is not None
    assert abs(nose[0] - 640.0) < 1e-3
    assert abs(nose[1] - 200.0) < 1e-3


def test_fall_detector_ignores_standing_and_brief_bend() -> None:
    fd = FallDetector(FallDetectorConfig(confirm_sec=2.0, fast_confirm_sec=1.2))
    standing = _make_standing_pose()
    fallen = _make_fallen_pose()

    # Standing for 3 seconds -> no alarm
    for t in np.linspace(0.0, 3.0, 10):
        assert fd.update([standing], float(t)) == []

    # Brief 0.6s crouch/horizontal then back up -> no false alarm
    assert fd.update([fallen], 3.2) == []
    assert fd.update([fallen], 3.8) == []
    assert fd.update([standing], 4.0) == []


def test_fall_detector_triggers_on_sustained_fall_and_respects_cooldown() -> None:
    fd = FallDetector(FallDetectorConfig(confirm_sec=2.0, fast_confirm_sec=1.0, cooldown_sec=10.0))
    standing = _make_standing_pose(top_y=60.0, height=220.0)
    fallen = _make_fallen_pose(floor_y=320.0)

    assert fd.update([standing], 0.0) == []
    assert fd.update([standing], 0.5) == []
    # Rapid downward drop + sustained horizontal posture >= 1.0s
    assert fd.update([fallen], 1.0) == []
    assert fd.update([fallen], 1.5) == []
    events = fd.update([fallen], 2.1)
    assert len(events) == 1
    assert events[0].event_type == "fall_detected"
    assert events[0].details["rapid_drop_detected"] is True
    assert events[0].details["torso_angle_deg"] > 70.0

    # Cooldown suppresses immediate repeats
    assert fd.update([fallen], 3.0) == []
    # After cooldown expires, fires again if still fallen
    events2 = fd.update([fallen], 12.5)
    assert len(events2) == 1


def test_gesture_recognizer_sustained_holds_and_cooldown() -> None:
    gr = GestureRecognizer(GestureConfig(hold_sec=1.0, cooldown_sec=4.0))
    neutral = _make_standing_pose()
    both = _make_standing_pose(left_hand_up=True, right_hand_up=True)
    right_only = _make_standing_pose(right_hand_up=True)
    left_only = _make_standing_pose(left_hand_up=True)

    # Neutral & brief wave (< 1.0s) do nothing
    assert gr.update([neutral], 0.0) == []
    assert gr.update([both], 0.5) == []
    assert gr.update([neutral], 1.0) == []

    # Sustained both hands up (>= 1.0s)
    assert gr.update([both], 2.0) == []
    evs = gr.update([both], 3.1)
    assert len(evs) == 1 and evs[0].event_type == "gesture_both_hands_up"
    # Cooldown blocks immediate re-fire
    assert gr.update([both], 4.0) == []

    # Switch to right hand up
    assert gr.update([right_only], 4.5) == []
    evs_r = gr.update([right_only], 5.6)
    assert len(evs_r) == 1 and evs_r[0].event_type == "gesture_right_hand_up"

    # Switch to left hand up
    assert gr.update([left_only], 6.0) == []
    evs_l = gr.update([left_only], 7.1)
    assert len(evs_l) == 1 and evs_l[0].event_type == "gesture_left_hand_up"


def test_render_pose_overlay_draws_without_error() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    pose = _make_fallen_pose()
    fd = FallDetector(FallDetectorConfig(confirm_sec=0.0, fast_confirm_sec=0.0))
    evs = fd.update([pose], 1.0)
    vis = render_pose_overlay(frame, [pose], evs)
    assert vis.shape == frame.shape
    assert int(vis.sum()) > 0


def test_pose_detector_tensorrt_fp16_runs_cleanly() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    eng = repo_root / "models" / "yolo11s-pose_fp16.engine"
    if not eng.exists():
        pytest.skip("yolo11s-pose_fp16.engine not built")
    det = PoseDetector("tensorrt_fp16", eng, imgsz=640, conf_thres=0.35)
    det.warmup(1, 3)
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)
    out = det.predict([dummy])
    assert len(out.poses) == 1
    assert out.infer_ms > 0.0

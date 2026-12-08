"""Data structures and COCO-17 skeleton definitions for YOLO11-Pose."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

# Standard COCO-17 keypoint indices
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# Pairs of keypoint indices for skeleton visualization
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (KP_NOSE, KP_LEFT_EYE),
    (KP_NOSE, KP_RIGHT_EYE),
    (KP_LEFT_EYE, KP_LEFT_EAR),
    (KP_RIGHT_EYE, KP_RIGHT_EAR),
    (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER),
    (KP_LEFT_SHOULDER, KP_LEFT_ELBOW),
    (KP_LEFT_ELBOW, KP_LEFT_WRIST),
    (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW),
    (KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
    (KP_LEFT_SHOULDER, KP_LEFT_HIP),
    (KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_LEFT_KNEE),
    (KP_LEFT_KNEE, KP_LEFT_ANKLE),
    (KP_RIGHT_HIP, KP_RIGHT_KNEE),
    (KP_RIGHT_KNEE, KP_RIGHT_ANKLE),
)


@dataclass
class PoseDetection:
    """Single detected person with bounding box and 17 COCO keypoints (x, y, conf)."""

    xyxy: tuple[float, float, float, float]
    conf: float
    keypoints: np.ndarray  # shape (17, 3): [x, y, vis_conf] in original frame pixels
    track_id: int | None = None

    @property
    def width(self) -> float:
        return max(1.0, self.xyxy[2] - self.xyxy[0])

    @property
    def height(self) -> float:
        return max(1.0, self.xyxy[3] - self.xyxy[1])

    @property
    def aspect_ratio(self) -> float:
        """Width / Height ratio (> 1.2 suggests horizontal posture)."""
        return self.width / self.height

    def keypoint(self, idx: int, min_conf: float = 0.35) -> tuple[float, float] | None:
        if self.keypoints.shape[0] <= idx:
            return None
        x, y, c = float(self.keypoints[idx, 0]), float(self.keypoints[idx, 1]), float(self.keypoints[idx, 2])
        if c < min_conf:
            return None
        return (x, y)

    def midpoint(self, idx_a: int, idx_b: int, min_conf: float = 0.35) -> tuple[float, float] | None:
        pa = self.keypoint(idx_a, min_conf=min_conf)
        pb = self.keypoint(idx_b, min_conf=min_conf)
        if pa is not None and pb is not None:
            return (0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]))
        return pa if pa is not None else pb

    @property
    def shoulder_mid(self) -> tuple[float, float] | None:
        return self.midpoint(KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER)

    @property
    def hip_mid(self) -> tuple[float, float] | None:
        return self.midpoint(KP_LEFT_HIP, KP_RIGHT_HIP)

    @property
    def torso_angle_deg(self) -> float | None:
        """Angle of torso (hip -> shoulder) relative to vertical in [0, 90] degrees.

        0 deg = upright standing; 90 deg = completely horizontal.
        """
        sh = self.shoulder_mid
        hp = self.hip_mid
        if sh is None or hp is None:
            return None
        dx = abs(sh[0] - hp[0])
        dy = abs(sh[1] - hp[1])
        if dx < 1e-3 and dy < 1e-3:
            return None
        return math.degrees(math.atan2(dx, dy))


@dataclass
class PoseOutput:
    poses: list[list[PoseDetection]] = field(default_factory=list)
    preprocess_ms: float = 0.0
    infer_ms: float = 0.0
    postprocess_ms: float = 0.0


@dataclass
class PoseEvent:
    """High-level semantic event emitted by FallDetector or GestureRecognizer."""

    event_type: str  # "fall_detected" | "gesture_both_hands_up" | "gesture_right_hand_up" | "gesture_left_hand_up"
    track_id: int
    timestamp: float
    confidence: float
    xyxy: tuple[float, float, float, float]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

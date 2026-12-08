"""Data structures for object detection and inference timing."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Detection:
    xyxy: tuple[float, float, float, float]
    conf: float
    class_id: int
    label: str = ""

    @property
    def cx(self) -> float:
        return 0.5 * (self.xyxy[0] + self.xyxy[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.xyxy[1] + self.xyxy[3])

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-center point (preferred for floor-plane ROI intrusion)."""
        return (self.cx, self.xyxy[3])


@dataclass
class InferenceOutput:
    detections: list[list[Detection]] = field(default_factory=list)
    preprocess_ms: float = 0.0
    infer_ms: float = 0.0
    postprocess_ms: float = 0.0

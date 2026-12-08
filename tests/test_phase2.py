"""Unit & integration tests for Phase 2 inference backends, ByteTrack, and Spatial Rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ezviz_cv.analytics import ROIZone, SpatialAnalyticsEngine, Tripwire
from ezviz_cv.inference import Detection, create_detector
from ezviz_cv.tracking import ByteTracker

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def test_bytetrack_maintains_stable_id_and_handles_brief_occlusion() -> None:
    tracker = ByteTracker(high_thresh=0.5, low_thresh=0.15, min_hits=1, max_lost_frames=5)
    # Moving person box across 6 frames, with a low-conf dip on frame 3
    confs = [0.85, 0.82, 0.25, 0.80, 0.88]
    track_ids = []
    for i, c in enumerate(confs):
        det = Detection(xyxy=(100 + i * 10, 100, 180 + i * 10, 260), conf=c, class_id=0, label="person")
        tracks = tracker.update([det], timestamp=float(i) * 0.1)
        assert len(tracks) == 1
        track_ids.append(tracks[0].track_id)
    assert len(set(track_ids)) == 1, f"Expected stable single track ID, got {track_ids}"


def test_spatial_analytics_roi_loitering_and_tripwire() -> None:
    roi = ROIZone(
        name="restricted",
        polygon=((100, 100), (300, 100), (300, 300), (100, 300)),
        target_labels=("person",),
        loitering_sec=2.0,
    )
    tw = Tripwire(name="gate", p1=(50, 200), p2=(350, 200), target_labels=("person",))
    tracker = ByteTracker(min_hits=1)
    engine = SpatialAnalyticsEngine(rois=[roi], tripwires=[tw])

    all_events = []
    # Person moves downward across y=200 (foot_point y goes 150 -> 250) and stays inside ROI
    y_positions = [150, 180, 220, 240, 250]
    timestamps = [0.0, 0.5, 1.0, 2.0, 3.0]
    for y_foot, ts in zip(y_positions, timestamps):
        det = Detection(xyxy=(160, y_foot - 80, 220, y_foot), conf=0.9, class_id=0, label="person")
        tracks = tracker.update([det], timestamp=ts)
        all_events.extend(engine.update(tracks, timestamp=ts))

    etypes = [e.event_type for e in all_events]
    assert "roi_intrusion" in etypes
    assert "loitering" in etypes
    assert "tripwire_in" in etypes or "tripwire_out" in etypes
    assert sum(engine.tripwire_counts["gate"].values()) == 1


@pytest.mark.parametrize(
    ("backend", "filename"),
    [
        ("pytorch_fp32", "yolo11s.pt"),
        ("pytorch_fp16", "yolo11s.pt"),
        ("onnxruntime_cuda", "yolo11s_dynamic.onnx"),
        ("tensorrt_fp16", "yolo11s_fp16.engine"),
        ("tensorrt_int8", "yolo11s_int8.engine"),
    ],
)
def test_detector_backends_run_cleanly(backend: str, filename: str) -> None:
    path = MODELS_DIR / filename
    if not path.exists():
        pytest.skip(f"Model artifact not exported yet: {path}")
    det = create_detector(backend, path, imgsz=640)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    out = det.predict([frame])
    assert len(out.detections) == 1
    assert out.infer_ms > 0.0

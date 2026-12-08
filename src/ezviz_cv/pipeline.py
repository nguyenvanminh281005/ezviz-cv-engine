"""Instrumented end-to-end CV pipeline connecting ingest -> inference -> tracking -> analytics -> render."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from ezviz_cv.analytics import AnalyticsEvent, ROIZone, SpatialAnalyticsEngine, Tripwire
from ezviz_cv.inference import BaseDetector
from ezviz_cv.ingest import FramePacket
from ezviz_cv.tracking import ByteTracker, Track


@dataclass
class StageTimings:
    decode_ms: float
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float
    track_analytics_ms: float
    render_ms: float

    @property
    def total_ms(self) -> float:
        return (
            self.decode_ms
            + self.preprocess_ms
            + self.infer_ms
            + self.postprocess_ms
            + self.track_analytics_ms
            + self.render_ms
        )


@dataclass
class PipelineResult:
    frame_id: int
    tracks: list[Track]
    events: list[AnalyticsEvent]
    timings: StageTimings
    annotated_frame: np.ndarray | None = None


def render_overlay(
    frame: np.ndarray,
    tracks: Sequence[Track],
    rois: Sequence[ROIZone] = (),
    tripwires: Sequence[Tripwire] = (),
    fps_text: str = "",
) -> np.ndarray:
    """Draw tracks, ROIs, and tripwires onto a copy of the frame."""
    canvas = frame.copy()
    for zone in rois:
        pts = np.asarray(zone.polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 200, 255), thickness=2)
        cv2.putText(
            canvas,
            zone.name,
            zone.polygon[0],
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            2,
        )
    for tw in tripwires:
        cv2.line(canvas, tw.p1, tw.p2, (255, 160, 0), 2)
    for tr in tracks:
        x1, y1, x2, y2 = map(int, tr.xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (16, 220, 128), 2)
        lbl = f"#{tr.track_id} {tr.label} {tr.conf:.2f}"
        cv2.putText(
            canvas,
            lbl,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (16, 220, 128),
            2,
        )
    if fps_text:
        cv2.putText(
            canvas,
            fps_text,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
    return canvas


class CVPipeline:
    """Single-stream instrumented CV pipeline."""

    def __init__(
        self,
        detector: BaseDetector,
        tracker: ByteTracker | None = None,
        analytics: SpatialAnalyticsEngine | None = None,
        render: bool = True,
    ) -> None:
        self.detector = detector
        self.tracker = tracker or ByteTracker()
        self.analytics = analytics or SpatialAnalyticsEngine()
        self.render = render

    def process(self, pkt: FramePacket) -> PipelineResult:
        out = self.detector.predict([pkt.frame])
        dets = out.detections[0] if out.detections else []

        t_track0 = time.perf_counter()
        ts = pkt.pts_sec if pkt.pts_sec is not None else (pkt.capture_mono_ns / 1e9)
        tracks = self.tracker.update(dets, timestamp=ts)
        events = self.analytics.update(tracks, timestamp=ts)
        track_ms = (time.perf_counter() - t_track0) * 1000.0

        t_ren0 = time.perf_counter()
        annotated = None
        if self.render:
            annotated = render_overlay(
                pkt.frame,
                tracks,
                rois=self.analytics.rois,
                tripwires=self.analytics.tripwires,
            )
        render_ms = (time.perf_counter() - t_ren0) * 1000.0

        timings = StageTimings(
            decode_ms=pkt.decode_ms,
            preprocess_ms=out.preprocess_ms,
            infer_ms=out.infer_ms,
            postprocess_ms=out.postprocess_ms,
            track_analytics_ms=track_ms,
            render_ms=render_ms,
        )
        return PipelineResult(
            frame_id=pkt.frame_id,
            tracks=tracks,
            events=events,
            timings=timings,
            annotated_frame=annotated,
        )

"""Pre/post-event rolling ring-buffer clip saver & Direction A EventPayload writer.

Maintains a bounded per-stream deque of recent frames (e.g., 3s pre-event).
When an AnalyticsEvent triggers, continues collecting post-event frames (e.g., 5s)
and encodes an MP4 evidence clip + keyframe JPEG + JSON EventPayload asynchronously
without blocking the real-time CV inference loop.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ezviz_cv.analytics import AnalyticsEvent


@dataclass
class EventPayload:
    """Shared event contract emitted by ezviz-cv-engine and consumed by ezviz-vlm-sentinel."""

    event_id: str
    stream_id: str
    event_type: str
    zone_name: str
    track_id: int
    label: str
    timestamp_iso: str
    dwell_sec: float
    xyxy: tuple[float, float, float, float]
    keyframe_path: str
    clip_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class _ActiveRecording:
    def __init__(
        self,
        payload: EventPayload,
        pre_frames: list[np.ndarray],
        remaining_post_frames: int,
        fps: float,
    ) -> None:
        self.payload = payload
        self.frames: list[np.ndarray] = list(pre_frames)
        self.remaining = remaining_post_frames
        self.fps = fps


class EventClipRingBuffer:
    """Per-stream rolling frame ring buffer with async MP4 + keyframe persistence."""

    def __init__(
        self,
        out_dir: Path,
        stream_id: str = "ezviz_main",
        fps: float = 15.0,
        pre_sec: float = 3.0,
        post_sec: float = 5.0,
        max_workers: int = 2,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.stream_id = stream_id
        self.fps = max(1.0, fps)
        self.pre_frames_cap = max(1, int(round(pre_sec * self.fps)))
        self.post_frames_cap = max(1, int(round(post_sec * self.fps)))

        self._ring: deque[np.ndarray] = deque(maxlen=self.pre_frames_cap)
        self._active: list[_ActiveRecording] = []
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="clip-io")
        self._seq = 0
        self._completed_payloads: list[EventPayload] = []

    def push_frame(self, frame_bgr: np.ndarray) -> None:
        """Append latest frame to ring buffer and feed any active post-event recordings."""
        frame_copy = frame_bgr.copy()
        finished: list[_ActiveRecording] = []
        with self._lock:
            self._ring.append(frame_copy)
            still_active: list[_ActiveRecording] = []
            for rec in self._active:
                rec.frames.append(frame_copy)
                rec.remaining -= 1
                if rec.remaining <= 0:
                    finished.append(rec)
                else:
                    still_active.append(rec)
            self._active = still_active

        for rec in finished:
            self._executor.submit(self._write_clip, rec)

    def trigger(self, event: AnalyticsEvent, keyframe_bgr: np.ndarray) -> EventPayload:
        """Save immediate keyframe JPEG and start async pre+post MP4 recording."""
        with self._lock:
            self._seq += 1
            ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            event_id = f"{self.stream_id}_{event.event_type}_{ts_str}_{self._seq:04d}"
            keyframe_path = self.out_dir / f"{event_id}.jpg"
            clip_path = self.out_dir / f"{event_id}.mp4"
            pre_snapshot = list(self._ring)

            payload = EventPayload(
                event_id=event_id,
                stream_id=self.stream_id,
                event_type=event.event_type,
                zone_name=event.zone_name,
                track_id=event.track_id,
                label=event.label,
                timestamp_iso=datetime.now().isoformat(),
                dwell_sec=event.dwell_sec,
                xyxy=event.xyxy,
                keyframe_path=str(keyframe_path),
                clip_path=str(clip_path),
            )
            self._active.append(
                _ActiveRecording(
                    payload=payload,
                    pre_frames=pre_snapshot,
                    remaining_post_frames=self.post_frames_cap,
                    fps=self.fps,
                )
            )

        kf_copy = keyframe_bgr.copy()
        self._executor.submit(self._write_keyframe, keyframe_path, kf_copy)
        return payload

    def _write_keyframe(self, path: Path, img: np.ndarray) -> None:
        cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    def _write_clip(self, rec: _ActiveRecording) -> None:
        if not rec.frames or not rec.payload.clip_path:
            return
        h, w = rec.frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(rec.payload.clip_path, fourcc, rec.fps, (w, h))
        try:
            for f in rec.frames:
                writer.write(f)
        finally:
            writer.release()

        meta_path = Path(rec.payload.clip_path).with_suffix(".json")
        meta_path.write_text(json.dumps(rec.payload.to_dict(), indent=2), encoding="utf-8")
        with self._lock:
            self._completed_payloads.append(rec.payload)

    def flush_and_close(self, timeout_sec: float = 10.0) -> list[EventPayload]:
        """Force-finalize any active recordings and wait for disk I/O to finish."""
        with self._lock:
            pending = list(self._active)
            self._active.clear()
        for rec in pending:
            self._executor.submit(self._write_clip, rec)
        self._executor.shutdown(wait=True)
        return list(self._completed_payloads)

"""Data structures for video ingestion and decode telemetry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FramePacket:
    """Single decoded video frame with monotonic timestamps and telemetry."""

    frame: np.ndarray
    frame_id: int
    pts_sec: float | None
    capture_mono_ns: int
    decode_ms: float
    stream_id: str
    width: int
    height: int
    dropped_since_last: int = 0


@dataclass
class IngestStats:
    """Snapshot of live RTSP reader health and drop statistics."""

    stream_id: str
    backend: str
    connected: bool
    frames_decoded: int
    frames_consumed: int
    frames_dropped: int
    reconnect_count: int
    avg_decode_ms: float
    last_frame_age_ms: float | None

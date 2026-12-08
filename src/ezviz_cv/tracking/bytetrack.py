"""Lightweight, self-contained ByteTrack multi-object tracker.

Implements two-stage association (high-confidence detections first, then
low-confidence detections against unmatched tracks) with constant-velocity
motion prediction and Hungarian IoU matching.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from ezviz_cv.inference.types import Detection


@dataclass
class Track:
    track_id: int
    xyxy: tuple[float, float, float, float]
    conf: float
    class_id: int
    label: str
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    velocity: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=64))

    @property
    def centroid(self) -> tuple[float, float]:
        return (0.5 * (self.xyxy[0] + self.xyxy[2]), 0.5 * (self.xyxy[1] + self.xyxy[3]))

    @property
    def foot_point(self) -> tuple[float, float]:
        return (0.5 * (self.xyxy[0] + self.xyxy[2]), self.xyxy[3])


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return (inter / union).astype(np.float32)


def _associate(
    tracks: list[Track],
    dets: list[Detection],
    iou_thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.asarray([t.xyxy for t in tracks], dtype=np.float32)
    d_boxes = np.asarray([d.xyxy for d in dets], dtype=np.float32)
    iou = _iou_matrix(t_boxes, d_boxes)

    # Disallow cross-class matching
    for ti, tr in enumerate(tracks):
        for di, det in enumerate(dets):
            if tr.class_id != det.class_id:
                iou[ti, di] = 0.0

    cost = 1.0 - iou
    row_ind, col_ind = linear_sum_assignment(cost)

    matches: list[tuple[int, int]] = []
    unmatched_t = set(range(len(tracks)))
    unmatched_d = set(range(len(dets)))

    for r, c in zip(row_ind, col_ind):
        if iou[r, c] >= iou_thresh:
            matches.append((int(r), int(c)))
            unmatched_t.discard(int(r))
            unmatched_d.discard(int(c))

    return matches, sorted(unmatched_t), sorted(unmatched_d)


class ByteTracker:
    """Two-stage ByteTrack tracker for real-time surveillance streams."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        iou_thresh_high: float = 0.25,
        iou_thresh_low: float = 0.40,
        max_lost_frames: int = 30,
        min_hits: int = 2,
        vel_alpha: float = 0.6,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh_high = iou_thresh_high
        self.iou_thresh_low = iou_thresh_low
        self.max_lost_frames = max_lost_frames
        self.min_hits = min_hits
        self.vel_alpha = vel_alpha

        self._next_id = 1
        self._tracks: list[Track] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def _predict_tracks(self) -> None:
        for tr in self._tracks:
            tr.age += 1
            tr.time_since_update += 1
            vx1, vy1, vx2, vy2 = tr.velocity
            # Mild velocity damping for lost tracks
            damp = 0.85 if tr.time_since_update > 1 else 1.0
            tr.xyxy = (
                tr.xyxy[0] + vx1 * damp,
                tr.xyxy[1] + vy1 * damp,
                tr.xyxy[2] + vx2 * damp,
                tr.xyxy[3] + vy2 * damp,
            )

    def _update_track(self, tr: Track, det: Detection, ts: float) -> None:
        old = tr.xyxy
        new = det.xyxy
        a = self.vel_alpha
        tr.velocity = (
            a * (new[0] - old[0]) + (1 - a) * tr.velocity[0],
            a * (new[1] - old[1]) + (1 - a) * tr.velocity[1],
            a * (new[2] - old[2]) + (1 - a) * tr.velocity[2],
            a * (new[3] - old[3]) + (1 - a) * tr.velocity[3],
        )
        tr.xyxy = new
        tr.conf = det.conf
        tr.hits += 1
        tr.time_since_update = 0
        tr.last_seen_ts = ts
        tr.history.append(tr.foot_point)

    def update(self, detections: Sequence[Detection], timestamp: float) -> list[Track]:
        self._predict_tracks()

        high_dets = [d for d in detections if d.conf >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.conf < self.high_thresh]

        # Stage 1: match all active tracks with high-confidence detections
        matches_1, unmatched_t_idx, unmatched_d_idx = _associate(
            self._tracks, high_dets, self.iou_thresh_high
        )
        for ti, di in matches_1:
            self._update_track(self._tracks[ti], high_dets[di], timestamp)

        # Stage 2: match remaining recently-seen tracks with low-confidence detections
        remaining_tracks = [self._tracks[i] for i in unmatched_t_idx if self._tracks[i].time_since_update <= 3]
        matches_2, _, _ = _associate(remaining_tracks, low_dets, self.iou_thresh_low)
        for ti, di in matches_2:
            self._update_track(remaining_tracks[ti], low_dets[di], timestamp)

        # Spawn new tracks for unmatched high-confidence detections
        for di in unmatched_d_idx:
            det = high_dets[di]
            tr = Track(
                track_id=self._next_id,
                xyxy=det.xyxy,
                conf=det.conf,
                class_id=det.class_id,
                label=det.label,
                first_seen_ts=timestamp,
                last_seen_ts=timestamp,
            )
            tr.history.append(tr.foot_point)
            self._tracks.append(tr)
            self._next_id += 1

        # Prune stale tracks
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_lost_frames]

        # Return confirmed active tracks
        return [
            t
            for t in self._tracks
            if t.time_since_update == 0 and (t.hits >= self.min_hits or t.age <= self.min_hits)
        ]

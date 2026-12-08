"""Spatial rules engine: ROI intrusion, loitering dwell timer, and directed tripwires.

Emits structured AnalyticsEvent payloads designed to feed both alerting sinks
and Direction A (`ezviz-vlm-sentinel`) downstream without coupling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import cv2
import numpy as np

from ezviz_cv.tracking.bytetrack import Track


@dataclass(frozen=True)
class ROIZone:
    name: str
    polygon: tuple[tuple[int, int], ...]
    target_labels: tuple[str, ...] = ("person",)
    loitering_sec: float = 5.0


@dataclass(frozen=True)
class Tripwire:
    name: str
    p1: tuple[int, int]
    p2: tuple[int, int]
    target_labels: tuple[str, ...] = ("person",)
    flip_direction: bool = False


@dataclass
class AnalyticsEvent:
    event_type: str  # "roi_intrusion" | "loitering" | "tripwire_in" | "tripwire_out"
    zone_name: str
    track_id: int
    label: str
    timestamp: float
    dwell_sec: float = 0.0
    xyxy: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def to_dict(self) -> dict:
        return asdict(self)


def _side_of_line(p: tuple[float, float], a: tuple[int, int], b: tuple[int, int]) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[int, int],
    q2: tuple[int, int],
) -> bool:
    s1 = _side_of_line(p1, q1, q2)
    s2 = _side_of_line(p2, q1, q2)
    if (s1 > 0 and s2 > 0) or (s1 < 0 and s2 < 0) or (s1 == 0 and s2 == 0):
        return False
    # Check bounding box overlap / opposite sides of segment p1-p2
    a1 = (p2[0] - p1[0]) * (q1[1] - p1[1]) - (p2[1] - p1[1]) * (q1[0] - p1[0])
    a2 = (p2[0] - p1[0]) * (q2[1] - p1[1]) - (p2[1] - p1[1]) * (q2[0] - p1[0])
    return (a1 <= 0 <= a2) or (a2 <= 0 <= a1)


class SpatialAnalyticsEngine:
    """Evaluates tracks against configured ROIs and tripwires."""

    def __init__(
        self,
        rois: Sequence[ROIZone] = (),
        tripwires: Sequence[Tripwire] = (),
    ) -> None:
        self.rois = list(rois)
        self.tripwires = list(tripwires)
        self._roi_contours = {
            z.name: np.asarray(z.polygon, dtype=np.int32).reshape((-1, 1, 2)) for z in self.rois
        }
        # (zone_name, track_id) -> entry timestamp
        self._roi_entry_ts: dict[tuple[str, int], float] = {}
        self._loiter_fired: set[tuple[str, int]] = set()
        self._tripwire_counts: dict[str, dict[str, int]] = {
            tw.name: {"in": 0, "out": 0} for tw in self.tripwires
        }
        # (tripwire_name, track_id) -> last counted timestamp (debounce)
        self._tripwire_last_ts: dict[tuple[str, int], float] = {}
        # When True (e.g. PTZ camera is panned away from Home angle), tripwires pause to avoid fake counts
        self.tripwire_paused: bool = False

    def update_tripwire(
        self,
        name: str,
        p1: tuple[int, int],
        p2: tuple[int, int],
        flip_direction: bool = False,
    ) -> None:
        """Hot-update a tripwire's coordinates and direction without restarting the pipeline."""
        updated: list[Tripwire] = []
        found = False
        for tw in self.tripwires:
            if tw.name == name:
                updated.append(
                    Tripwire(
                        name=tw.name,
                        p1=p1,
                        p2=p2,
                        target_labels=tw.target_labels,
                        flip_direction=flip_direction,
                    )
                )
                found = True
            else:
                updated.append(tw)
        if not found:
            updated.append(Tripwire(name=name, p1=p1, p2=p2, flip_direction=flip_direction))
            self._tripwire_counts[name] = {"in": 0, "out": 0}
        self.tripwires = updated

    @property
    def tripwire_counts(self) -> dict[str, dict[str, int]]:
        return self._tripwire_counts

    def update(self, tracks: Sequence[Track], timestamp: float) -> list[AnalyticsEvent]:
        events: list[AnalyticsEvent] = []
        active_ids = {t.track_id for t in tracks}

        # Evaluate ROIs
        for zone in self.rois:
            contour = self._roi_contours[zone.name]
            for tr in tracks:
                if zone.target_labels and tr.label not in zone.target_labels:
                    continue
                pt = tr.foot_point
                inside = cv2.pointPolygonTest(contour, pt, False) >= 0
                key = (zone.name, tr.track_id)
                if inside:
                    if key not in self._roi_entry_ts:
                        self._roi_entry_ts[key] = timestamp
                        events.append(
                            AnalyticsEvent(
                                event_type="roi_intrusion",
                                zone_name=zone.name,
                                track_id=tr.track_id,
                                label=tr.label,
                                timestamp=timestamp,
                                dwell_sec=0.0,
                                xyxy=tr.xyxy,
                            )
                        )
                    else:
                        dwell = timestamp - self._roi_entry_ts[key]
                        if dwell >= zone.loitering_sec and key not in self._loiter_fired:
                            self._loiter_fired.add(key)
                            events.append(
                                AnalyticsEvent(
                                    event_type="loitering",
                                    zone_name=zone.name,
                                    track_id=tr.track_id,
                                    label=tr.label,
                                    timestamp=timestamp,
                                    dwell_sec=round(dwell, 2),
                                    xyxy=tr.xyxy,
                                )
                            )
                else:
                    self._roi_entry_ts.pop(key, None)
                    self._loiter_fired.discard(key)

        # Evaluate Tripwires (paused while PTZ is moved away from Home preset)
        if not self.tripwire_paused:
            for tw in self.tripwires:
                for tr in tracks:
                    if tw.target_labels and tr.label not in tw.target_labels:
                        continue
                    if len(tr.history) < 2:
                        continue
                    prev_pt = tr.history[-2]
                    curr_pt = tr.history[-1]
                    key = (tw.name, tr.track_id)
                    if timestamp - self._tripwire_last_ts.get(key, -1e9) < 1.0:
                        continue
                    if _segments_intersect(prev_pt, curr_pt, tw.p1, tw.p2):
                        s_prev = _side_of_line(prev_pt, tw.p1, tw.p2)
                        is_in = (s_prev < 0) if not tw.flip_direction else (s_prev > 0)
                        direction = "in" if is_in else "out"
                        self._tripwire_counts[tw.name][direction] += 1
                        self._tripwire_last_ts[key] = timestamp
                        events.append(
                            AnalyticsEvent(
                                event_type=f"tripwire_{direction}",
                                zone_name=tw.name,
                                track_id=tr.track_id,
                                label=tr.label,
                                timestamp=timestamp,
                                xyxy=tr.xyxy,
                            )
                        )

        # Clean up vanished track states
        for key in list(self._roi_entry_ts.keys()):
            if key[1] not in active_ids:
                self._roi_entry_ts.pop(key, None)
                self._loiter_fired.discard(key)

        return events

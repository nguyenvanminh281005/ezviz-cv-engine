"""Multi-stream micro-batching CV engine for 1..16 concurrent RTSP streams."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Sequence

from ezviz_cv.analytics import AnalyticsEvent, ROIZone, SpatialAnalyticsEngine, Tripwire
from ezviz_cv.inference import BaseDetector
from ezviz_cv.ingest import FramePacket, LatestFrameRTSPReader
from ezviz_cv.telemetry import HardwareSampler, HardwareSummary, latency_stats
from ezviz_cv.tracking import ByteTracker, Track


@dataclass
class MultiStreamReport:
    num_streams: int
    duration_sec: float
    decode_backend: str
    detect_backend: str
    resize_wh: tuple[int, int] | None
    total_frames_decoded: int
    total_frames_processed: int
    total_frames_dropped: int
    drop_rate_pct: float
    aggregate_fps: float
    per_stream_fps: float
    avg_batch_size: float
    batch_infer_latency_ms: dict[str, float]
    e2e_frame_latency_ms: dict[str, float]
    hardware: HardwareSummary
    per_stream_counts: dict[str, int] = field(default_factory=dict)


class MultiStreamEngine:
    """Runs N concurrent LatestFrameRTSPReaders into a single dynamic micro-batched detector.

    Each stream maintains isolated ByteTrack and SpatialAnalyticsEngine state while
    sharing one GPU inference engine (TensorRT FP16/INT8) via dynamic micro-batching.
    """

    def __init__(
        self,
        stream_urls: Sequence[str],
        detector: BaseDetector,
        decode_backend: str = "pyav_nvdec",
        resize_wh: tuple[int, int] | None = (640, 360),
        max_batch_size: int = 16,
        batch_wait_ms: float = 8.0,
        rois: Sequence[ROIZone] = (),
        tripwires: Sequence[Tripwire] = (),
    ) -> None:
        self.stream_urls = list(stream_urls)
        self.detector = detector
        self.decode_backend = decode_backend
        self.resize_wh = resize_wh
        self.max_batch_size = max_batch_size
        self.batch_wait_ms = batch_wait_ms

        self.stream_ids = [f"stream_{i:02d}" for i in range(len(self.stream_urls))]
        self._readers: dict[str, LatestFrameRTSPReader] = {}
        self._trackers: dict[str, ByteTracker] = {sid: ByteTracker() for sid in self.stream_ids}
        self._analytics: dict[str, SpatialAnalyticsEngine] = {
            sid: SpatialAnalyticsEngine(rois=rois, tripwires=tripwires) for sid in self.stream_ids
        }

    def run_for(self, duration_sec: float = 15.0, warmup_sec: float = 3.0) -> MultiStreamReport:
        """Start all streams, warm up, measure for duration_sec, and stop cleanly."""
        for sid, url in zip(self.stream_ids, self.stream_urls):
            reader = LatestFrameRTSPReader(
                source=url,
                backend=self.decode_backend,
                stream_id=sid,
                resize_wh=self.resize_wh,
                rtsp_timeout_sec=6.0,
            )
            reader.start()
            self._readers[sid] = reader

        # Wait for streams to produce initial frames (up to 10s for HEVC GOP)
        deadline = time.monotonic() + 10.0
        ready_streams: set[str] = set()
        while len(ready_streams) < len(self.stream_ids) and time.monotonic() < deadline:
            for sid, r in self._readers.items():
                if sid not in ready_streams and r.stats().frames_decoded > 0:
                    ready_streams.add(sid)
            time.sleep(0.05)

        # Warmup phase
        t_warm_end = time.monotonic() + warmup_sec
        while time.monotonic() < t_warm_end:
            batch = self._gather_microbatch()
            if batch:
                self._process_microbatch(batch)

        # Snapshot baseline counters before timed measurement window
        base_decoded = {sid: r.stats().frames_decoded for sid, r in self._readers.items()}
        base_dropped = {sid: r.stats().frames_dropped for sid, r in self._readers.items()}

        batch_infer_ms: list[float] = []
        e2e_lat_ms: list[float] = []
        batch_sizes: list[int] = []
        per_stream_processed = {sid: 0 for sid in self.stream_ids}

        sampler = HardwareSampler(interval_sec=0.05)
        sampler.start()
        t_start = time.perf_counter()
        t_end = t_start + duration_sec

        try:
            while time.perf_counter() < t_end:
                batch = self._gather_microbatch()
                if not batch:
                    continue
                b_infer_ms, frame_e2es = self._process_microbatch(batch)
                batch_infer_ms.append(b_infer_ms)
                batch_sizes.append(len(batch))
                e2e_lat_ms.extend(frame_e2es)
                for pkt in batch:
                    per_stream_processed[pkt.stream_id] += 1
        finally:
            wall_sec = time.perf_counter() - t_start
            hw = sampler.stop()
            end_decoded = {sid: r.stats().frames_decoded for sid, r in self._readers.items()}
            end_dropped = {sid: r.stats().frames_dropped for sid, r in self._readers.items()}
            for r in self._readers.values():
                r.stop()
            self._readers.clear()

        tot_dec = sum(max(0, end_decoded[s] - base_decoded[s]) for s in self.stream_ids)
        tot_drop = sum(max(0, end_dropped[s] - base_dropped[s]) for s in self.stream_ids)
        tot_proc = sum(per_stream_processed.values())
        drop_pct = (100.0 * tot_drop / max(tot_dec, 1))
        agg_fps = tot_proc / max(wall_sec, 1e-6)

        return MultiStreamReport(
            num_streams=len(self.stream_ids),
            duration_sec=round(wall_sec, 2),
            decode_backend=self.decode_backend,
            detect_backend=self.detector.backend_name,
            resize_wh=self.resize_wh,
            total_frames_decoded=tot_dec,
            total_frames_processed=tot_proc,
            total_frames_dropped=tot_drop,
            drop_rate_pct=round(drop_pct, 2),
            aggregate_fps=round(agg_fps, 2),
            per_stream_fps=round(agg_fps / max(len(self.stream_ids), 1), 2),
            avg_batch_size=round(sum(batch_sizes) / max(len(batch_sizes), 1), 2),
            batch_infer_latency_ms=latency_stats(batch_infer_ms),
            e2e_frame_latency_ms=latency_stats(e2e_lat_ms),
            hardware=hw,
            per_stream_counts=per_stream_processed,
        )

    def _gather_microbatch(self) -> list[FramePacket]:
        """Collect up to max_batch_size fresh frames across readers within batch_wait_ms."""
        batch: list[FramePacket] = []
        seen: set[str] = set()
        deadline = time.monotonic() + (self.batch_wait_ms / 1000.0)
        target = min(len(self.stream_ids), self.max_batch_size)

        while len(batch) < target:
            got_any = False
            for sid in self.stream_ids:
                if sid in seen:
                    continue
                pkt = self._readers[sid].read(timeout_sec=0.0)
                if pkt is not None:
                    batch.append(pkt)
                    seen.add(sid)
                    got_any = True
                    if len(batch) >= target:
                        break
            if len(batch) >= target or time.monotonic() >= deadline:
                break
            if not got_any:
                time.sleep(0.001)
        return batch

    def _process_microbatch(self, batch: list[FramePacket]) -> tuple[float, list[float]]:
        frames = [p.frame for p in batch]
        out = self.detector.predict(frames)
        now_ns = time.monotonic_ns()
        frame_e2es: list[float] = []

        for pkt, dets in zip(batch, out.detections):
            ts = pkt.pts_sec if pkt.pts_sec is not None else (pkt.capture_mono_ns / 1e9)
            tracks = self._trackers[pkt.stream_id].update(dets, timestamp=ts)
            self._analytics[pkt.stream_id].update(tracks, timestamp=ts)
            # True processing latency: from decoded frame ready -> micro-batch -> TRT -> ByteTrack+Rules
            e2e_ms = (time.monotonic_ns() - pkt.capture_mono_ns) / 1e6
            frame_e2es.append(e2e_ms)

        batch_total_infer_ms = out.preprocess_ms + out.infer_ms + out.postprocess_ms
        _ = now_ns
        return batch_total_infer_ms, frame_e2es

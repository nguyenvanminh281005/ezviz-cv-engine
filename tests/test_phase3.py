"""Unit & integration tests for Phase 3: Clip Ring Buffer, EventDispatcher, Metrics HTTP, MultiStream."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from ezviz_cv.analytics import AnalyticsEvent
from ezviz_cv.inference import create_detector
from ezviz_cv.multistream import MultiStreamEngine
from ezviz_cv.sinks import EventClipRingBuffer, EventDispatcher
from ezviz_cv.telemetry.metrics import TelemetryHTTPServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_clip_ring_buffer_writes_keyframe_mp4_and_json(tmp_path: Path) -> None:
    ring = EventClipRingBuffer(out_dir=tmp_path, stream_id="cam0", fps=10.0, pre_sec=0.5, post_sec=0.5)
    frame = np.full((180, 320, 3), 80, dtype=np.uint8)
    for _ in range(6):
        ring.push_frame(frame)

    ev = AnalyticsEvent(
        event_type="roi_intrusion",
        zone_name="door",
        track_id=7,
        label="person",
        timestamp=1.0,
        xyxy=(10.0, 20.0, 100.0, 150.0),
    )
    payload = ring.trigger(ev, frame)
    for _ in range(6):
        ring.push_frame(frame)

    done = ring.flush_and_close()
    assert len(done) == 1
    assert Path(payload.keyframe_path).exists()
    assert payload.clip_path and Path(payload.clip_path).exists()
    assert Path(payload.clip_path).with_suffix(".json").exists()


def test_event_dispatcher_cooldown_and_jsonl(tmp_path: Path) -> None:
    jsonl = tmp_path / "events.jsonl"
    disp = EventDispatcher(jsonl_path=jsonl, cooldown_sec=60.0)
    assert disp.should_dispatch("cam0", "door", "roi_intrusion") is True
    assert disp.should_dispatch("cam0", "door", "roi_intrusion") is False  # suppressed by cooldown
    assert disp.suppressed_count == 1

    ring = EventClipRingBuffer(out_dir=tmp_path, stream_id="cam0", fps=10.0, pre_sec=0.2, post_sec=0.2)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    ev = AnalyticsEvent("roi_intrusion", "door", 1, "person", 0.0)
    payload = ring.trigger(ev, frame)
    disp.dispatch(payload)
    ring.flush_and_close()

    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event_type"] == "roi_intrusion"


def test_telemetry_http_server_metrics_and_health() -> None:
    srv = TelemetryHTTPServer(host="127.0.0.1", port=19108).start()
    try:
        srv.set_gauge("ezviz_stream_fps", 15.0)
        srv.inc_counter("ezviz_frames_dropped_total", 3)
        with urllib.request.urlopen("http://127.0.0.1:19108/health", timeout=2) as r:
            assert r.status == 200
        with urllib.request.urlopen("http://127.0.0.1:19108/metrics", timeout=2) as r:
            body = r.read().decode("utf-8")
            assert "ezviz_stream_fps 15.0000" in body
            assert "ezviz_frames_dropped_total 3" in body
    finally:
        srv.stop()


def test_multistream_engine_offline_two_streams() -> None:
    engine_path = REPO_ROOT / "models" / "yolo11s_fp16.engine"
    clips = sorted((REPO_ROOT / "data" / "samples").glob("*768x432*.mp4"))
    if not engine_path.exists() or not clips:
        pytest.skip("Missing TRT engine or sample clip")
    det = create_detector("tensorrt_fp16", engine_path, imgsz=640)
    ms = MultiStreamEngine(
        stream_urls=[str(clips[-1]), str(clips[-1])],
        detector=det,
        decode_backend="pyav_nvdec",
        resize_wh=(640, 360),
    )
    rep = ms.run_for(duration_sec=1.0, warmup_sec=0.3)
    assert rep.total_frames_processed > 0
    assert rep.aggregate_fps > 0.0

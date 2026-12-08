"""Unit and integration tests for Phase 1 video decoders and bounded RTSP reader."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from ezviz_cv.ingest import DECODER_REGISTRY, LatestFrameRTSPReader, create_decoder

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "data" / "samples"


def _sample_clip(tag: str) -> Path:
    clips = sorted(SAMPLES_DIR.glob(f"*{tag}*.mp4"))
    if not clips:
        pytest.skip(f"No sample clip matching *{tag}*.mp4 in {SAMPLES_DIR}")
    return clips[-1]


@pytest.mark.parametrize("backend", list(DECODER_REGISTRY.keys()))
def test_decoder_reads_main_hevc_clip(backend: str) -> None:
    clip = _sample_clip("2304x1296")
    frames = []
    with create_decoder(backend, str(clip), stream_id="test_main") as dec:
        for pkt in dec.frames():
            frames.append(pkt)
            if len(frames) >= 10:
                break
    assert len(frames) == 10
    assert frames[0].frame.shape == (1296, 2304, 3)
    assert frames[0].decode_ms >= 0.0


@pytest.mark.parametrize("backend", list(DECODER_REGISTRY.keys()))
def test_decoder_resize_to_640x360(backend: str) -> None:
    clip = _sample_clip("2304x1296")
    with create_decoder(backend, str(clip), resize_wh=(640, 360)) as dec:
        pkt = next(dec.frames())
    assert pkt.frame.shape == (360, 640, 3)
    assert pkt.width == 640
    assert pkt.height == 360


def test_latest_frame_reader_drops_stale_frames_on_slow_consumer() -> None:
    clip = _sample_clip("768x432")
    with LatestFrameRTSPReader(source=str(clip), backend="pyav_nvdec", stream_id="test_drop") as r:
        pkt1 = r.read(timeout_sec=5.0)
        assert pkt1 is not None
        # Sleep so the fast offline decoder produces many frames into the size-1 slot
        time.sleep(0.15)
        pkt2 = r.read(timeout_sec=5.0)
        st = r.stats()
        assert pkt2 is not None
        assert st.frames_decoded > st.frames_consumed
        assert st.frames_dropped > 0

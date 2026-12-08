"""Resilient live RTSP reader with bounded drop-oldest slot & auto-reconnect watchdog."""

from __future__ import annotations

import logging
import threading
import time

from ezviz_cv.ingest.decoders import BaseVideoDecoder, create_decoder
from ezviz_cv.ingest.types import FramePacket, IngestStats

logger = logging.getLogger(__name__)


class LatestFrameRTSPReader:
    """Background RTSP reader guaranteeing bounded latency (size-1 drop-oldest slot).

    Unlike a naive cv2.VideoCapture loop where unread frames pile up in FFmpeg's
    internal buffer causing multi-second lag, this reader decouples decoding from
    inference and overwrites any unconsumed older frame with the latest frame.
    """

    def __init__(
        self,
        source: str,
        backend: str = "pyav_nvdec",
        stream_id: str = "ezviz_main",
        resize_wh: tuple[int, int] | None = None,
        rtsp_timeout_sec: float = 5.0,
        reconnect_initial_sec: float = 0.5,
        reconnect_max_sec: float = 5.0,
    ) -> None:
        self.source = source
        self.backend = backend
        self.stream_id = stream_id
        self.resize_wh = resize_wh
        self.rtsp_timeout_sec = rtsp_timeout_sec
        self.reconnect_initial_sec = reconnect_initial_sec
        self.reconnect_max_sec = reconnect_max_sec

        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._active_decoder: BaseVideoDecoder | None = None

        self._latest_packet: FramePacket | None = None
        self._pending_drops = 0

        self._connected = False
        self._frames_decoded = 0
        self._frames_consumed = 0
        self._frames_dropped = 0
        self._reconnect_count = 0
        self._decode_ms_sum = 0.0
        self._last_frame_mono_ns: int | None = None

    def start(self) -> "LatestFrameRTSPReader":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name=f"rtsp-{self.stream_id}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        dec = self._active_decoder
        if dec is not None:
            try:
                dec.interrupt()
            except Exception:
                pass
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None

    def read(self, timeout_sec: float = 5.0) -> FramePacket | None:
        """Return the newest decoded FramePacket, waiting up to timeout_sec."""
        deadline = time.monotonic() + timeout_sec
        with self._cond:
            while self._latest_packet is None:
                if self._stop_event.is_set():
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)

            pkt = self._latest_packet
            pkt.dropped_since_last = self._pending_drops
            self._latest_packet = None
            self._pending_drops = 0
            self._frames_consumed += 1
            return pkt

    def stats(self) -> IngestStats:
        with self._cond:
            avg_dec = (
                self._decode_ms_sum / self._frames_decoded if self._frames_decoded > 0 else 0.0
            )
            age_ms = (
                (time.monotonic_ns() - self._last_frame_mono_ns) / 1e6
                if self._last_frame_mono_ns is not None
                else None
            )
            return IngestStats(
                stream_id=self.stream_id,
                backend=self.backend,
                connected=self._connected,
                frames_decoded=self._frames_decoded,
                frames_consumed=self._frames_consumed,
                frames_dropped=self._frames_dropped,
                reconnect_count=self._reconnect_count,
                avg_decode_ms=round(avg_dec, 3),
                last_frame_age_ms=round(age_ms, 2) if age_ms is not None else None,
            )

    def _worker_loop(self) -> None:
        backoff = self.reconnect_initial_sec
        first_attempt = True

        while not self._stop_event.is_set():
            decoder = create_decoder(
                backend=self.backend,
                source=self.source,
                stream_id=self.stream_id,
                resize_wh=self.resize_wh,
                rtsp_timeout_sec=self.rtsp_timeout_sec,
            )
            self._active_decoder = decoder
            try:
                decoder.open()
                with self._cond:
                    self._connected = True
                if not first_attempt:
                    with self._cond:
                        self._reconnect_count += 1
                first_attempt = False
                backoff = self.reconnect_initial_sec

                for pkt in decoder.frames():
                    if self._stop_event.is_set():
                        break
                    with self._cond:
                        if self._latest_packet is not None:
                            self._frames_dropped += 1
                            self._pending_drops += 1
                        self._latest_packet = pkt
                        self._frames_decoded += 1
                        self._decode_ms_sum += pkt.decode_ms
                        self._last_frame_mono_ns = pkt.capture_mono_ns
                        self._cond.notify_all()
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.warning(
                        "[%s] Stream error (%s); reconnecting in %.1fs...",
                        self.stream_id,
                        exc,
                        backoff,
                    )
            finally:
                with self._cond:
                    self._connected = False
                decoder.close()
                self._active_decoder = None

            if not self._stop_event.is_set():
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2.0, self.reconnect_max_sec)

    def __enter__(self) -> "LatestFrameRTSPReader":
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()

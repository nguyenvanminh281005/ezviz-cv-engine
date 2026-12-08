"""Pluggable CPU and GPU NVDEC video decoders for offline clips and live RTSP.

Supported backends:
  - ``opencv_cpu``        : cv2.VideoCapture (FFmpeg CPU baseline)
  - ``pyav_cpu``          : PyAV software decode (multi-threaded CPU HEVC/H264)
  - ``pyav_nvdec``        : PyAV hardware GPU decode via hevc_cuvid / h264_cuvid
  - ``ffmpeg_nvdec``      : Subprocess ffmpeg -hwaccel cuda -c:v <codec>_cuvid
                            (supports optional GPU scale_cuda before host copy)
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from typing import Iterator

import av
import cv2
import numpy as np

from ezviz_cv.ingest.types import FramePacket

_CUVID_LOCK = threading.Lock()


def _is_rtsp(source: str) -> bool:
    return source.lower().startswith("rtsp://")


class BaseVideoDecoder(ABC):
    """Unified interface yielding decoded BGR24 FramePackets."""

    backend_name: str = "base"

    def __init__(
        self,
        source: str,
        stream_id: str = "cam0",
        resize_wh: tuple[int, int] | None = None,
        rtsp_timeout_sec: float = 5.0,
    ) -> None:
        self.source = source
        self.stream_id = stream_id
        self.resize_wh = resize_wh
        self.rtsp_timeout_sec = rtsp_timeout_sec

    @abstractmethod
    def open(self) -> None:
        """Initialize decoder resources."""

    @abstractmethod
    def frames(self) -> Iterator[FramePacket]:
        """Yield FramePackets until EOF or stream error."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying decoder resources."""

    def interrupt(self) -> None:
        """Thread-safe signal to unblock a blocking read() if supported."""
        return

    def __enter__(self) -> "BaseVideoDecoder":
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class OpenCVCPUDecoder(BaseVideoDecoder):
    """Baseline OpenCV VideoCapture (CPU FFmpeg)."""

    backend_name = "opencv_cpu"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        if _is_rtsp(self.source):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;tcp|timeout;{int(self.rtsp_timeout_sec * 1_000_000)}"
            )
        self._cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if not self._cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open source: {self.source}")

    def frames(self) -> Iterator[FramePacket]:
        if self._cap is None:
            self.open()
        assert self._cap is not None

        frame_id = 0
        while True:
            t0 = time.perf_counter()
            ok, img = self._cap.read()
            if not ok or img is None:
                break
            if self.resize_wh is not None:
                img = cv2.resize(img, self.resize_wh, interpolation=cv2.INTER_LINEAR)
            decode_ms = (time.perf_counter() - t0) * 1000.0
            pts_msec = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            pts_sec = (pts_msec / 1000.0) if pts_msec >= 0 else None
            h, w = img.shape[:2]
            yield FramePacket(
                frame=img,
                frame_id=frame_id,
                pts_sec=pts_sec,
                capture_mono_ns=time.monotonic_ns(),
                decode_ms=decode_ms,
                stream_id=self.stream_id,
                width=w,
                height=h,
            )
            frame_id += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class PyAVCPUDecoder(BaseVideoDecoder):
    """PyAV multi-threaded software decoder."""

    backend_name = "pyav_cpu"

    def __init__(self, *args, threads: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.threads = threads
        self._container: av.container.InputContainer | None = None

    def open(self) -> None:
        opts = {}
        if _is_rtsp(self.source):
            opts = {
                "rtsp_transport": "tcp",
                "stimeout": str(int(self.rtsp_timeout_sec * 1_000_000)),
                "fflags": "nobuffer+discardcorrupt",
                "flags": "low_delay",
                "probesize": "32768",
                "analyzeduration": "0",
                "max_delay": "0",
            }
        self._container = av.open(self.source, options=opts, timeout=self.rtsp_timeout_sec)
        vstream = self._container.streams.video[0]
        if _is_rtsp(self.source) and self.threads == 0:
            # Avoid multi-frame threading reorder delay on live RTSP streams
            vstream.thread_count = 1
        else:
            vstream.thread_type = "AUTO"
            if self.threads > 0:
                vstream.thread_count = self.threads

    def frames(self) -> Iterator[FramePacket]:
        if self._container is None:
            self.open()
        assert self._container is not None

        vstream = self._container.streams.video[0]
        tb = float(vstream.time_base) if vstream.time_base else None
        frame_id = 0
        t0 = time.perf_counter()

        for av_frame in self._container.decode(video=0):
            if self.resize_wh is not None:
                img = av_frame.to_ndarray(
                    format="bgr24",
                    width=self.resize_wh[0],
                    height=self.resize_wh[1],
                )
            else:
                img = av_frame.to_ndarray(format="bgr24")
            decode_ms = (time.perf_counter() - t0) * 1000.0
            pts_sec = (av_frame.pts * tb) if (av_frame.pts is not None and tb) else None
            h, w = img.shape[:2]
            yield FramePacket(
                frame=img,
                frame_id=frame_id,
                pts_sec=pts_sec,
                capture_mono_ns=time.monotonic_ns(),
                decode_ms=decode_ms,
                stream_id=self.stream_id,
                width=w,
                height=h,
            )
            frame_id += 1
            t0 = time.perf_counter()

    def close(self) -> None:
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
            self._container = None


class PyAVNVDECDecoder(BaseVideoDecoder):
    """PyAV hardware GPU NVDEC decoder using hevc_cuvid / h264_cuvid."""

    backend_name = "pyav_nvdec"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._container: av.container.InputContainer | None = None
        self._codec_ctx: av.codec.CodecContext | None = None
        self._bsf: av.BitStreamFilterContext | None = None
        self._stream: av.video.stream.VideoStream | None = None

    def open(self) -> None:
        opts = {}
        if _is_rtsp(self.source):
            opts = {
                "rtsp_transport": "tcp",
                "stimeout": str(int(self.rtsp_timeout_sec * 1_000_000)),
                "fflags": "nobuffer+discardcorrupt",
                "flags": "low_delay",
                "probesize": "32768",
                "analyzeduration": "0",
                "max_delay": "0",
            }
        self._container = av.open(self.source, options=opts, timeout=self.rtsp_timeout_sec)
        vstream = self._container.streams.video[0]
        self._stream = vstream

        src_codec = vstream.codec_context.name
        cuvid_map = {"hevc": "hevc_cuvid", "h264": "h264_cuvid"}
        cuvid_name = cuvid_map.get(src_codec)
        if cuvid_name is None:
            raise RuntimeError(f"Unsupported codec for NVDEC: {src_codec}")

        dec = av.codec.Codec(cuvid_name, "r").create()
        if self.resize_wh is not None:
            # CUVID hardware built-in resize directly on NVDEC silicon!
            dec.options = {"resize": f"{self.resize_wh[0]}x{self.resize_wh[1]}"}

        # Convert MP4 length-prefixed packets to Annex-B for standalone CUVID decoder
        bsf_name = "hevc_mp4toannexb" if src_codec == "hevc" else "h264_mp4toannexb"
        if not _is_rtsp(self.source):
            try:
                self._bsf = av.BitStreamFilterContext(bsf_name, vstream)
            except Exception:
                self._bsf = None

        if vstream.codec_context.extradata and self._bsf is None:
            dec.extradata = vstream.codec_context.extradata
        with _CUVID_LOCK:
            dec.open()
        self._codec_ctx = dec

    def frames(self) -> Iterator[FramePacket]:
        if self._container is None or self._codec_ctx is None or self._stream is None:
            self.open()
        assert self._container is not None
        assert self._codec_ctx is not None
        assert self._stream is not None

        tb = float(self._stream.time_base) if self._stream.time_base else None
        frame_id = 0
        t0 = time.perf_counter()

        for packet in self._container.demux(self._stream):
            if packet.dts is None and packet.pts is None and packet.size == 0:
                # Flush decoder at EOF
                decoded = self._codec_ctx.decode(None)
            else:
                packets_to_decode = (
                    self._bsf.filter(packet) if self._bsf is not None else [packet]
                )
                decoded = []
                for pkt in packets_to_decode:
                    decoded.extend(self._codec_ctx.decode(pkt))

            for av_frame in decoded:
                img = av_frame.to_ndarray(format="bgr24")
                decode_ms = (time.perf_counter() - t0) * 1000.0
                pts_sec = (av_frame.pts * tb) if (av_frame.pts is not None and tb) else None
                h, w = img.shape[:2]
                yield FramePacket(
                    frame=img,
                    frame_id=frame_id,
                    pts_sec=pts_sec,
                    capture_mono_ns=time.monotonic_ns(),
                    decode_ms=decode_ms,
                    stream_id=self.stream_id,
                    width=w,
                    height=h,
                )
                frame_id += 1
                t0 = time.perf_counter()

    def close(self) -> None:
        self._bsf = None
        if self._codec_ctx is not None:
            with _CUVID_LOCK:
                try:
                    self._codec_ctx.close()
                except Exception:
                    pass
            self._codec_ctx = None
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
            self._container = None


class FFmpegNVDECDecoder(BaseVideoDecoder):
    """Subprocess FFmpeg NVDEC pipeline with optional GPU CUVID resize."""

    backend_name = "ffmpeg_nvdec"
    _probe_cache: dict[str, tuple[str, int, int]] = {}

    def __init__(self, *args, codec: str | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._codec_hint = codec
        self._proc: subprocess.Popen | None = None
        self._out_w = 0
        self._out_h = 0

    def _probe_dimensions_and_codec(self) -> tuple[str, int, int]:
        with _CUVID_LOCK:
            cached = self._probe_cache.get(self.source)
            if cached is not None:
                return cached
        opts = (
            {
                "rtsp_transport": "tcp",
                "stimeout": str(int(self.rtsp_timeout_sec * 1_000_000)),
            }
            if _is_rtsp(self.source)
            else {}
        )
        with av.open(self.source, options=opts, timeout=self.rtsp_timeout_sec) as c:
            vs = c.streams.video[0]
            info = (vs.codec_context.name, vs.codec_context.width, vs.codec_context.height)
        with _CUVID_LOCK:
            self._probe_cache[self.source] = info
        return info

    def open(self) -> None:
        codec, src_w, src_h = self._probe_dimensions_and_codec()
        codec = self._codec_hint or codec
        cuvid_dec = "hevc_cuvid" if codec == "hevc" else "h264_cuvid"

        if self.resize_wh is not None:
            self._out_w, self._out_h = self.resize_wh
        else:
            self._out_w, self._out_h = src_w, src_h

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if _is_rtsp(self.source):
            cmd += [
                "-rtsp_transport",
                "tcp",
                "-timeout",
                str(int(self.rtsp_timeout_sec * 1_000_000)),
                "-fflags",
                "nobuffer+discardcorrupt",
                "-flags",
                "low_delay",
                "-probesize",
                "32768",
                "-analyzeduration",
                "0",
                "-max_delay",
                "0",
            ]
        cmd += ["-hwaccel", "cuda", "-c:v", cuvid_dec]
        if self.resize_wh is not None:
            cmd += ["-resize", f"{self._out_w}x{self._out_h}"]
        cmd += [
            "-i",
            self.source,
            "-an",
            "-sn",
            "-dn",
            "-flush_packets",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0 if _is_rtsp(self.source) else (self._out_w * self._out_h * 3 * 2),
        )

    def frames(self) -> Iterator[FramePacket]:
        if self._proc is None:
            self.open()
        assert self._proc is not None and self._proc.stdout is not None

        frame_bytes = self._out_w * self._out_h * 3
        frame_id = 0
        stdout = self._proc.stdout

        while True:
            t0 = time.perf_counter()
            raw = stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            img = np.frombuffer(raw, dtype=np.uint8).reshape((self._out_h, self._out_w, 3)).copy()
            decode_ms = (time.perf_counter() - t0) * 1000.0
            yield FramePacket(
                frame=img,
                frame_id=frame_id,
                pts_sec=None,
                capture_mono_ns=time.monotonic_ns(),
                decode_ms=decode_ms,
                stream_id=self.stream_id,
                width=self._out_w,
                height=self._out_h,
            )
            frame_id += 1

    def interrupt(self) -> None:
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdout:
                    self._proc.stdout.close()
                if self._proc.stderr:
                    self._proc.stderr.close()
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


DECODER_REGISTRY: dict[str, type[BaseVideoDecoder]] = {
    "opencv_cpu": OpenCVCPUDecoder,
    "pyav_cpu": PyAVCPUDecoder,
    "pyav_nvdec": PyAVNVDECDecoder,
    "ffmpeg_nvdec": FFmpegNVDECDecoder,
}


def create_decoder(
    backend: str,
    source: str,
    stream_id: str = "cam0",
    resize_wh: tuple[int, int] | None = None,
    rtsp_timeout_sec: float = 5.0,
) -> BaseVideoDecoder:
    if backend not in DECODER_REGISTRY:
        raise ValueError(f"Unknown backend '{backend}'. Choose from {list(DECODER_REGISTRY)}")
    return DECODER_REGISTRY[backend](
        source=source,
        stream_id=stream_id,
        resize_wh=resize_wh,
        rtsp_timeout_sec=rtsp_timeout_sec,
    )

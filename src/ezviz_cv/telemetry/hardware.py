"""Background NVML + psutil telemetry sampler for reproducible benchmarks."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import psutil

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None


@dataclass
class HardwareSummary:
    samples: int
    gpu_name: str
    proc_cpu_mean_pct: float
    proc_cpu_max_pct: float
    sys_cpu_mean_pct: float
    rss_max_mb: float
    gpu_util_mean_pct: float
    gpu_util_max_pct: float
    nvdec_util_mean_pct: float
    nvdec_util_max_pct: float
    vram_used_mean_mb: float
    vram_used_max_mb: float
    power_mean_w: float
    temp_max_c: float

    def to_dict(self) -> dict:
        return asdict(self)


def latency_stats(values_ms: Sequence[float]) -> dict[str, float]:
    if not values_ms:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


class HardwareSampler:
    """Samples process + child CPU/RAM and NVIDIA GPU/NVDEC/VRAM/Power metrics."""

    def __init__(self, interval_sec: float = 0.05, gpu_index: int = 0) -> None:
        self.interval_sec = interval_sec
        self.gpu_index = gpu_index
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process(os.getpid())

        self._nvml_ok = False
        self._handle = None
        self._gpu_name = "unknown"

        self._proc_cpu: list[float] = []
        self._sys_cpu: list[float] = []
        self._rss_mb: list[float] = []
        self._gpu_util: list[float] = []
        self._nvdec_util: list[float] = []
        self._vram_mb: list[float] = []
        self._power_w: list[float] = []
        self._temp_c: list[float] = []

    def _init_nvml(self) -> None:
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self._gpu_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
            self._nvml_ok = True
        except Exception:
            self._nvml_ok = False

    def _prime_cpu(self) -> None:
        self._proc.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        for child in self._proc.children(recursive=True):
            try:
                child.cpu_percent(interval=None)
            except psutil.Error:
                pass

    def _sample_once(self) -> None:
        # Include child processes (e.g. ffmpeg subprocess) in process CPU & RSS
        cpu_total = 0.0
        rss_bytes = 0
        try:
            cpu_total += self._proc.cpu_percent(interval=None)
            rss_bytes += self._proc.memory_info().rss
            for child in self._proc.children(recursive=True):
                try:
                    cpu_total += child.cpu_percent(interval=None)
                    rss_bytes += child.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            pass

        self._proc_cpu.append(cpu_total)
        self._sys_cpu.append(psutil.cpu_percent(interval=None))
        self._rss_mb.append(rss_bytes / (1024 * 1024))

        if self._nvml_ok and self._handle is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                self._gpu_util.append(float(util.gpu))
            except Exception:
                pass
            try:
                dec_util, _ = pynvml.nvmlDeviceGetDecoderUtilization(self._handle)
                self._nvdec_util.append(float(dec_util))
            except Exception:
                pass
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                self._vram_mb.append(mem.used / (1024 * 1024))
            except Exception:
                pass
            try:
                power_mw = pynvml.nvmlDeviceGetPowerUsage(self._handle)
                self._power_w.append(power_mw / 1000.0)
            except Exception:
                pass
            try:
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._handle, pynvml.NVML_TEMPERATURE_GPU
                )
                self._temp_c.append(float(temp))
            except Exception:
                pass

    def _run(self) -> None:
        self._prime_cpu()
        time.sleep(self.interval_sec)
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_sec)

    def start(self) -> "HardwareSampler":
        self._init_nvml()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="hw-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> HardwareSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self._proc_cpu:
            self._sample_once()
        if self._nvml_ok:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_ok = False

        def _mean(xs: list[float]) -> float:
            return round(float(np.mean(xs)), 2) if xs else 0.0

        def _max(xs: list[float]) -> float:
            return round(float(np.max(xs)), 2) if xs else 0.0

        return HardwareSummary(
            samples=len(self._proc_cpu),
            gpu_name=self._gpu_name,
            proc_cpu_mean_pct=_mean(self._proc_cpu),
            proc_cpu_max_pct=_max(self._proc_cpu),
            sys_cpu_mean_pct=_mean(self._sys_cpu),
            rss_max_mb=_max(self._rss_mb),
            gpu_util_mean_pct=_mean(self._gpu_util),
            gpu_util_max_pct=_max(self._gpu_util),
            nvdec_util_mean_pct=_mean(self._nvdec_util),
            nvdec_util_max_pct=_max(self._nvdec_util),
            vram_used_mean_mb=_mean(self._vram_mb),
            vram_used_max_mb=_max(self._vram_mb),
            power_mean_w=_mean(self._power_w),
            temp_max_c=_max(self._temp_c),
        )

    def __enter__(self) -> "HardwareSampler":
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()

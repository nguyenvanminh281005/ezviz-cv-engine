#!/usr/bin/env python3
"""Benchmark B4: Multi-Stream RTSP Scaling & Saturation Test (1..16 streams via MediaMTX).

Publishes the real EZVIZ CS-TY1 2304x1296@15fps HEVC clip into a local MediaMTX
RTSP server (`rtsp://127.0.0.1:18554/ezviz_main`), then scales concurrent RTSP
readers across [1, 2, 4, 8, 12, 16] streams into MultiStreamEngine with dynamic
micro-batching on TensorRT 11 FP16.

Also runs a head-to-head 16-stream comparison: `pyav_nvdec` vs `pyav_cpu`.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from rich.console import Console

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ezviz_cv.analytics import ROIZone, Tripwire  # noqa: E402
from ezviz_cv.inference import create_detector  # noqa: E402
from ezviz_cv.multistream import MultiStreamEngine  # noqa: E402

console = Console()


class RTSPPublisher:
    """Loops a real EZVIZ HEVC MP4 clip into MediaMTX over TCP RTSP at native framerate."""

    def __init__(self, clip_path: Path, rtsp_target: str) -> None:
        self.clip_path = clip_path
        self.rtsp_target = rtsp_target
        self._proc: subprocess.Popen | None = None

    def start(self) -> "RTSPPublisher":
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-re",
            "-stream_loop",
            "-1",
            "-i",
            str(self.clip_path),
            "-an",
            "-c:v",
            "copy",
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            self.rtsp_target,
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(2.5)
        if self._proc.poll() is not None:
            err = self._proc.stderr.read().decode("utf-8", errors="ignore") if self._proc.stderr else ""
            raise RuntimeError(f"FFmpeg RTSP publisher exited early: {err}")
        return self

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def __enter__(self) -> "RTSPPublisher":
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()


def render_charts(report: dict[str, Any], out_png: Path) -> None:
    scaling = report["nvdec_scaling"]
    counts = [r["num_streams"] for r in scaling]
    agg_fps = [r["aggregate_fps"] for r in scaling]
    per_fps = [r["per_stream_fps"] for r in scaling]
    p50_e2e = [r["e2e_frame_latency_ms"]["p50"] for r in scaling]
    p95_e2e = [r["e2e_frame_latency_ms"]["p95"] for r in scaling]
    cpu_pct = [r["hardware"]["proc_cpu_mean_pct"] for r in scaling]
    gpu_pct = [r["hardware"]["gpu_util_mean_pct"] for r in scaling]
    nvdec_pct = [r["hardware"]["nvdec_util_mean_pct"] for r in scaling]
    vram_mb = [r["hardware"]["vram_used_max_mb"] for r in scaling]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=150)
    fig.suptitle(
        f"Benchmark B4: Multi-Stream RTSP Scaling (1..{max(counts)} × EZVIZ 2K HEVC @ 15 FPS)\n"
        f"GPU: {report['gpu']} | Backend: ffmpeg_nvdec (640p CUVID) + TensorRT 11 FP16 Micro-Batching",
        fontsize=11.5,
        fontweight="bold",
    )

    # 1. Aggregate FPS & Per-Stream FPS
    ax = axes[0, 0]
    ax2 = ax.twinx()
    l1 = ax.plot(counts, agg_fps, marker="o", linewidth=2.2, color="#10b981", label="Aggregate FPS")
    l2 = ax2.plot(counts, per_fps, marker="s", linewidth=2.0, linestyle="--", color="#3b82f6", label="Per-Stream FPS")
    ax2.axhline(15.0, linestyle=":", color="#64748b", alpha=0.8, label="Camera Native (15 FPS)")
    for c, f in zip(counts, agg_fps):
        ax.text(c, f + max(agg_fps) * 0.03, f"{f:.0f}", ha="center", fontsize=8)
    ax.set_title("1. Multi-Stream Throughput Scaling")
    ax.set_xlabel("Concurrent RTSP Streams")
    ax.set_ylabel("Aggregate FPS", color="#10b981")
    ax2.set_ylabel("Per-Stream Effective FPS", color="#3b82f6")
    ax2.set_ylim(0, 20)
    ax.set_xticks(counts)
    ax.grid(True, alpha=0.3)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8)

    # 2. E2E Frame Latency P50 & P95 vs 35ms SLO
    ax = axes[0, 1]
    ax.plot(counts, p50_e2e, marker="o", linewidth=2.0, color="#10b981", label="E2E P50 (ms)")
    ax.plot(counts, p95_e2e, marker="s", linewidth=2.2, color="#ef4444", label="E2E P95 (ms)")
    ax.axhline(35.0, linestyle="--", color="#ef4444", alpha=0.6, label="SLO Target (35 ms P95)")
    for c, v in zip(counts, p95_e2e):
        ax.text(c, v + 0.8, f"{v:.1f}ms", ha="center", fontsize=8)
    ax.set_title("2. End-to-End Frame Latency vs Stream Count")
    ax.set_xlabel("Concurrent RTSP Streams")
    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(counts)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Hardware Utilization (GPU / NVDEC / CPU / VRAM)
    ax = axes[1, 0]
    ax2 = ax.twinx()
    l1 = ax.plot(counts, gpu_pct, marker="o", linewidth=2.0, color="#10b981", label="GPU Util %")
    l2 = ax.plot(counts, nvdec_pct, marker="^", linewidth=2.0, color="#f59e0b", label="NVDEC Util %")
    l3 = ax.plot(counts, cpu_pct, marker="s", linewidth=2.0, color="#ef4444", label="Proc CPU % (multi-core)")
    l4 = ax2.plot(counts, vram_mb, marker="d", linewidth=1.8, linestyle="--", color="#8b5cf6", label="Peak VRAM (MB)")
    ax.set_title("3. Hardware Utilization & VRAM Footprint")
    ax.set_xlabel("Concurrent RTSP Streams")
    ax.set_ylabel("Utilization (%)")
    ax2.set_ylabel("Peak VRAM (MB)", color="#8b5cf6")
    ax.set_xticks(counts)
    ax.grid(True, alpha=0.3)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.5)

    # 4. 16-Stream Head-to-Head: pyav_nvdec vs pyav_cpu
    ax = axes[1, 1]
    cmp_data = report.get("max_stream_cpu_vs_nvdec", {})
    if cmp_data.get("ffmpeg_nvdec") and cmp_data.get("pyav_cpu"):
        nv = cmp_data["ffmpeg_nvdec"]
        cp = cmp_data["pyav_cpu"]
        metrics = ["Agg FPS", "E2E P95 (ms)", "Proc CPU %"]
        nv_vals = [nv["aggregate_fps"], nv["e2e_frame_latency_ms"]["p95"], nv["hardware"]["proc_cpu_mean_pct"]]
        cp_vals = [cp["aggregate_fps"], cp["e2e_frame_latency_ms"]["p95"], cp["hardware"]["proc_cpu_mean_pct"]]
        xi = np.arange(len(metrics))
        ax.bar(xi - 0.18, cp_vals, 0.35, label="pyav_cpu + TRT FP16", color="#3b82f6")
        ax.bar(xi + 0.18, nv_vals, 0.35, label="ffmpeg_nvdec + TRT FP16", color="#10b981")
        for i, (cv, nvv) in enumerate(zip(cp_vals, nv_vals)):
            ax.text(i - 0.18, cv + max(cv, nvv) * 0.02, f"{cv:.1f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + 0.18, nvv + max(cv, nvv) * 0.02, f"{nvv:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"4. {nv['num_streams']}-Stream Decode Comparison: CPU vs NVDEC")
        ax.set_xticks(xi)
        ax.set_xticklabels(metrics, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "CPU comparison skipped", ha="center", va="center")
        ax.set_title("4. Max-Stream CPU vs NVDEC")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def render_markdown(report: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Benchmark B4 Results: Multi-Stream RTSP Scaling & Saturation (MediaMTX)",
        "",
        f"- **Date:** `{report['timestamp']}`",
        f"- **GPU:** `{report['gpu']}`",
        f"- **Source Stream:** Real EZVIZ CS-TY1 `2304×1296@15fps HEVC` replayed via local MediaMTX TCP RTSP",
        f"- **Pipeline:** `ffmpeg_nvdec` (CUVID hardware resize → `640×360`) + `TensorRT 11 FP16` dynamic micro-batching + per-stream `ByteTrack` & `SpatialAnalytics`",
        "",
        "## 1. Stream Scaling Table (1 → 16 Concurrent 2K HEVC RTSP Streams)",
        "",
        "| Streams | Agg FPS | Per-Stream FPS | Avg Batch | Drop % | E2E P50 (ms) | E2E P95 (ms) | Proc CPU % | GPU % | NVDEC % | Peak VRAM (MB) | Power (W) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["nvdec_scaling"]:
        hw = r["hardware"]
        e2e = r["e2e_frame_latency_ms"]
        lines.append(
            f"| **{r['num_streams']}** | **{r['aggregate_fps']:.1f}** | {r['per_stream_fps']:.2f} | "
            f"{r['avg_batch_size']:.2f} | {r['drop_rate_pct']:.1f}% | "
            f"{e2e['p50']:.2f} | **{e2e['p95']:.2f}** | "
            f"{hw['proc_cpu_mean_pct']:.1f}% | {hw['gpu_util_mean_pct']:.1f}% | "
            f"{hw['nvdec_util_mean_pct']:.1f}% | {hw['vram_used_max_mb']:.0f} | {hw['power_mean_w']:.1f} |"
        )

    cmp_data = report.get("max_stream_cpu_vs_nvdec")
    if cmp_data and cmp_data.get("pyav_cpu") and cmp_data.get("ffmpeg_nvdec"):
        lines.extend(
            [
                "",
                f"## 2. {cmp_data['ffmpeg_nvdec']['num_streams']}-Stream Head-to-Head: CPU Decode vs GPU NVDEC",
                "",
                "| Decode Backend | Agg FPS | Per-Stream FPS | Drop % | E2E P95 (ms) | Proc CPU % | NVDEC % | Peak VRAM (MB) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key in ("pyav_cpu", "ffmpeg_nvdec"):
            r = cmp_data[key]
            hw = r["hardware"]
            lines.append(
                f"| `{key}` | **{r['aggregate_fps']:.1f}** | {r['per_stream_fps']:.2f} | "
                f"{r['drop_rate_pct']:.1f}% | {r['e2e_frame_latency_ms']['p95']:.2f} | "
                f"**{hw['proc_cpu_mean_pct']:.1f}%** | {hw['nvdec_util_mean_pct']:.1f}% | {hw['vram_used_max_mb']:.0f} |"
            )

    lines.extend(["", "![Benchmark B4 Chart](b4_multistream_chart.png)", ""])
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark B4: Multi-Stream RTSP Stress Test.")
    parser.add_argument("--rtsp-url", default="rtsp://127.0.0.1:18554/ezviz_main")
    parser.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16])
    parser.add_argument("--duration", type=float, default=12.0, help="Measurement seconds per level")
    parser.add_argument("--warmup", type=float, default=3.0, help="Warmup seconds per level")
    parser.add_argument("--engine", default=str(REPO_ROOT / "models" / "yolo11s_fp16.engine"))
    args = parser.parse_args()

    clips = sorted((REPO_ROOT / "data" / "samples").glob("*2304x1296*.mp4"))
    if not clips:
        console.print("[red]Missing 2304x1296 sample clip in data/samples/.[/red]")
        return 1
    clip = clips[-1]

    roi = ROIZone(
        name="entry_zone",
        polygon=((64, 140), (576, 140), (576, 350), (64, 350)),
        target_labels=("person",),
        loitering_sec=5.0,
    )
    tw = Tripwire(name="door_line", p1=(80, 220), p2=(560, 220), target_labels=("person",))

    console.print(f"[bold cyan]Benchmark B4[/bold cyan] | Publishing {clip.name} -> {args.rtsp_url}")

    det = create_detector("tensorrt_fp16", args.engine, imgsz=640)
    det.warmup(batch_size=4, iters=20)

    scaling_rows: list[dict[str, Any]] = []
    cmp_cpu_vs_nvdec: dict[str, Any] = {}

    with RTSPPublisher(clip, args.rtsp_url):
        for n in args.streams:
            gc.collect()
            torch.cuda.empty_cache()
            engine = MultiStreamEngine(
                stream_urls=[args.rtsp_url] * n,
                detector=det,
                decode_backend="ffmpeg_nvdec",
                resize_wh=(640, 360),
                max_batch_size=16,
                batch_wait_ms=8.0,
                rois=[roi],
                tripwires=[tw],
            )
            rep = engine.run_for(duration_sec=args.duration, warmup_sec=args.warmup)
            row = asdict(rep)
            scaling_rows.append(row)
            console.print(
                f"  N={n:2d} (NVDEC) | Agg={rep.aggregate_fps:6.1f} FPS ({rep.per_stream_fps:5.2f}/stream) | "
                f"Batch={rep.avg_batch_size:4.1f} | Drop={rep.drop_rate_pct:4.1f}% | "
                f"E2E P95={rep.e2e_frame_latency_ms['p95']:5.2f}ms | "
                f"CPU={rep.hardware.proc_cpu_mean_pct:5.1f}% GPU={rep.hardware.gpu_util_mean_pct:4.1f}% "
                f"NVDEC={rep.hardware.nvdec_util_mean_pct:4.1f}% VRAM={rep.hardware.vram_used_max_mb:5.0f}MB"
            )

        # Head-to-head CPU vs NVDEC at max stream count
        max_n = max(args.streams)
        cmp_cpu_vs_nvdec["ffmpeg_nvdec"] = scaling_rows[-1]
        console.print(f"\n[bold]>>> {max_n}-Stream CPU Decode Comparison (pyav_cpu + TRT FP16)...[/bold]")
        cpu_engine = MultiStreamEngine(
            stream_urls=[args.rtsp_url] * max_n,
            detector=det,
            decode_backend="pyav_cpu",
            resize_wh=(640, 360),
            max_batch_size=16,
            batch_wait_ms=8.0,
            rois=[roi],
            tripwires=[tw],
        )
        cpu_rep = cpu_engine.run_for(duration_sec=args.duration, warmup_sec=args.warmup)
        cmp_cpu_vs_nvdec["pyav_cpu"] = asdict(cpu_rep)
        console.print(
            f"  N={max_n:2d} (CPU)   | Agg={cpu_rep.aggregate_fps:6.1f} FPS ({cpu_rep.per_stream_fps:5.2f}/stream) | "
            f"Drop={cpu_rep.drop_rate_pct:4.1f}% | E2E P95={cpu_rep.e2e_frame_latency_ms['p95']:5.2f}ms | "
            f"CPU={cpu_rep.hardware.proc_cpu_mean_pct:5.1f}% GPU={cpu_rep.hardware.gpu_util_mean_pct:4.1f}% "
            f"NVDEC={cpu_rep.hardware.nvdec_util_mean_pct:4.1f}%"
        )

    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "clip": clip.name,
        "nvdec_scaling": scaling_rows,
        "max_stream_cpu_vs_nvdec": cmp_cpu_vs_nvdec,
    }
    (out_dir / "b4_multistream_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_markdown(report, out_dir / "b4_multistream_summary.md")
    render_charts(report, out_dir / "b4_multistream_chart.png")
    console.print("\n[bold green]Saved Benchmark B4 JSON, Markdown & Chart PNG![/bold green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Benchmark B3: End-to-End Stage Latency Breakdown on EZVIZ CS-TY1 (2304x1296 HEVC).

Measures exact per-stage latency (P50 / P95 / P99 & percentage bottleneck share):
  1. Decode (CPU OpenCV vs GPU PyAV NVDEC)
  2. Preprocess (Letterbox + BGR->RGB + normalize)
  3. Detection Inference (PyTorch FP32 vs TensorRT FP16 vs TensorRT INT8)
  4. Postprocess (GPU/CPU Batched NMS + box scaling)
  5. ByteTrack + Spatial Analytics (ROI + Tripwire + Loitering)
  6. Overlay Render
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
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

from ezviz_cv.analytics import ROIZone, SpatialAnalyticsEngine, Tripwire  # noqa: E402
from ezviz_cv.inference import create_detector  # noqa: E402
from ezviz_cv.ingest import create_decoder  # noqa: E402
from ezviz_cv.pipeline import CVPipeline  # noqa: E402
from ezviz_cv.telemetry import HardwareSampler, latency_stats  # noqa: E402
from ezviz_cv.tracking import ByteTracker  # noqa: E402

console = Console()


def run_pipeline_config(
    name: str,
    clip_path: Path,
    decode_backend: str,
    detect_backend: str,
    model_path: Path,
    resize_wh: tuple[int, int] | None,
    render: bool = True,
) -> dict[str, Any]:
    torch.cuda.empty_cache()
    gc.collect()

    det = create_detector(detect_backend, model_path, imgsz=640)
    det.warmup(batch_size=1, iters=40)

    # Configure realistic ROI + Tripwire scaled to decoded resolution
    w, h = resize_wh if resize_wh else (2304, 1296)
    roi = ROIZone(
        name="entry_zone",
        polygon=((int(0.1 * w), int(0.4 * h)), (int(0.9 * w), int(0.4 * h)), (int(0.9 * w), int(0.95 * h)), (int(0.1 * w), int(0.95 * h))),
        target_labels=("person",),
        loitering_sec=5.0,
    )
    tw = Tripwire(
        name="door_line",
        p1=(int(0.15 * w), int(0.6 * h)),
        p2=(int(0.85 * w), int(0.6 * h)),
        target_labels=("person",),
    )
    pipe = CVPipeline(
        detector=det,
        tracker=ByteTracker(),
        analytics=SpatialAnalyticsEngine(rois=[roi], tripwires=[tw]),
        render=render,
    )

    stages: dict[str, list[float]] = {
        "decode": [],
        "preprocess": [],
        "infer": [],
        "postprocess": [],
        "track_analytics": [],
        "render": [],
        "total": [],
    }
    total_tracks = 0
    total_events = 0

    sampler = HardwareSampler(interval_sec=0.05)
    sampler.start()
    t_wall0 = time.perf_counter()

    with create_decoder(decode_backend, str(clip_path), resize_wh=resize_wh) as dec:
        for idx, pkt in enumerate(dec.frames()):
            res = pipe.process(pkt)
            if idx < 15:  # skip initial warmup frames
                continue
            tm = res.timings
            stages["decode"].append(tm.decode_ms)
            stages["preprocess"].append(tm.preprocess_ms)
            stages["infer"].append(tm.infer_ms)
            stages["postprocess"].append(tm.postprocess_ms)
            stages["track_analytics"].append(tm.track_analytics_ms)
            stages["render"].append(tm.render_ms)
            stages["total"].append(tm.total_ms)
            total_tracks += len(res.tracks)
            total_events += len(res.events)

    wall_sec = time.perf_counter() - t_wall0
    hw = sampler.stop()
    n_frames = len(stages["total"])
    e2e_fps = n_frames / max(wall_sec, 1e-6)

    stats = {k: latency_stats(v) for k, v in stages.items()}
    console.print(
        f"  {name:34s} | {e2e_fps:6.1f} FPS | "
        f"Total P50={stats['total']['p50']:5.2f}ms P95={stats['total']['p95']:5.2f}ms | "
        f"Dec={stats['decode']['p50']:.2f} Pre={stats['preprocess']['p50']:.2f} "
        f"Inf={stats['infer']['p50']:.2f} NMS={stats['postprocess']['p50']:.2f} "
        f"Trk={stats['track_analytics']['p50']:.2f} Ren={stats['render']['p50']:.2f}"
    )

    del det
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "name": name,
        "decode_backend": decode_backend,
        "detect_backend": detect_backend,
        "decode_resolution": f"{w}x{h}",
        "frames_measured": n_frames,
        "e2e_fps": round(e2e_fps, 2),
        "total_track_observations": total_tracks,
        "total_events": total_events,
        "stages_ms": stats,
        "hardware": hw.to_dict(),
    }


def render_charts(report: dict[str, Any], out_png: Path) -> None:
    configs = report["configs"]
    names = [c["name"] for c in configs]
    stage_keys = ["decode", "preprocess", "infer", "postprocess", "track_analytics", "render"]
    stage_labels = ["Decode", "Preprocess", "Inference", "Postprocess (NMS)", "ByteTrack+Spatial", "Render"]
    stage_colors = ["#3b82f6", "#f59e0b", "#10b981", "#8b5cf6", "#ec4899", "#64748b"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=150)
    fig.suptitle(
        f"Benchmark B3: End-to-End Stage Latency Breakdown (EZVIZ CS-TY1 2304x1296 HEVC)\n"
        f"GPU: {report['gpu']}",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Stacked horizontal bar (Mean ms per stage)
    ax = axes[0]
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for sk, sl, col in zip(stage_keys, stage_labels, stage_colors):
        vals = np.array([c["stages_ms"][sk]["mean"] for c in configs])
        ax.barh(y, vals, left=left, label=sl, color=col, height=0.55)
        left += vals
    for i, tot in enumerate(left):
        ax.text(tot + 0.15, i, f"{tot:.2f} ms ({configs[i]['e2e_fps']:.0f} FPS)", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Stage Latency (ms)")
    ax.set_title("1. Per-Stage Breakdown (Mean ms)")
    ax.set_xlim(0, max(left) * 1.32)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel 2: Total E2E P50 / P95 / P99 vs 35ms SLO
    ax = axes[1]
    x = np.arange(len(names))
    w = 0.25
    p50 = [c["stages_ms"]["total"]["p50"] for c in configs]
    p95 = [c["stages_ms"]["total"]["p95"] for c in configs]
    p99 = [c["stages_ms"]["total"]["p99"] for c in configs]
    ax.bar(x - w, p50, w, label="P50", color="#10b981")
    ax.bar(x, p95, w, label="P95", color="#3b82f6")
    ax.bar(x + w, p99, w, label="P99", color="#ef4444")
    for i, v in enumerate(p95):
        ax.text(i, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(35.0, linestyle="--", color="#ef4444", alpha=0.75, label="Target SLO (35 ms P95)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, fontsize=8)
    ax.set_ylabel("Total End-to-End Latency (ms)")
    ax.set_title("2. Total Pipeline Latency Tail (P50 / P95 / P99)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def render_markdown(report: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Benchmark B3 Results: End-to-End Pipeline Stage Breakdown",
        "",
        f"- **Date:** `{report['timestamp']}`",
        f"- **GPU:** `{report['gpu']}`",
        f"- **Source Clip:** `{report['clip']}` (EZVIZ CS-TY1 2304×1296 HEVC)",
        "",
        "| Pipeline Config | E2E FPS | Decode | Preprocess | Infer | NMS | Track+Rules | Render | **Total P50** | **Total P95** | CPU % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report["configs"]:
        s = c["stages_ms"]
        hw = c["hardware"]
        lines.append(
            f"| `{c['name']}` | **{c['e2e_fps']:.1f}** | "
            f"{s['decode']['mean']:.2f} | {s['preprocess']['mean']:.2f} | {s['infer']['mean']:.2f} | "
            f"{s['postprocess']['mean']:.2f} | {s['track_analytics']['mean']:.2f} | {s['render']['mean']:.2f} | "
            f"**{s['total']['p50']:.2f} ms** | **{s['total']['p95']:.2f} ms** | {hw['proc_cpu_mean_pct']:.0f}% |"
        )
    lines.extend(["", "![Benchmark B3 Chart](b3_pipeline_chart.png)", ""])
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark B3: End-to-End Stage Breakdown.")
    parser.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--stem", default="yolo11s")
    args = parser.parse_args()

    clips = sorted((REPO_ROOT / "data" / "samples").glob("*2304x1296*.mp4"))
    if not clips:
        console.print("[red]Missing 2304x1296 sample clip in data/samples/.[/red]")
        return 1
    clip = clips[-1]
    mdir = Path(args.models_dir)

    configs_spec = [
        ("Baseline: OpenCV + PyTorch FP32 (2K)", "opencv_cpu", "pytorch_fp32", mdir / f"{args.stem}.pt", None),
        ("Optimized: NVDEC + TRT FP16 (2K)", "pyav_nvdec", "tensorrt_fp16", mdir / f"{args.stem}_fp16.engine", None),
        ("Optimized: NVDEC + TRT FP16 (640p)", "pyav_nvdec", "tensorrt_fp16", mdir / f"{args.stem}_fp16.engine", (640, 360)),
        ("Max Speed: NVDEC + TRT INT8 (640p)", "pyav_nvdec", "tensorrt_int8", mdir / f"{args.stem}_int8.engine", (640, 360)),
    ]

    console.print(f"[bold cyan]Benchmark B3[/bold cyan] | Clip: {clip.name}")
    results = []
    for name, dec_b, det_b, mpath, res in configs_spec:
        results.append(run_pipeline_config(name, clip, dec_b, det_b, mpath, res, render=True))

    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "clip": clip.name,
        "configs": results,
    }
    (out_dir / "b3_pipeline_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_markdown(report, out_dir / "b3_pipeline_summary.md")
    render_charts(report, out_dir / "b3_pipeline_chart.png")
    console.print("\n[bold green]Saved Benchmark B3 JSON, Markdown & Chart PNG![/bold green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Benchmark B2: Video Decode & Live RTSP Ingest (CPU vs GPU NVDEC + Buffer Drift).

Part 1 — Offline Throughput & Decode Latency (Recorded EZVIZ HEVC Clips):
  Compares 4 decode backends across 3 real workloads:
    A. Main Stream Full-Res  (2304x1296 HEVC -> 2304x1296 BGR)
    B. Main Stream Downscale (2304x1296 HEVC -> 640x360 BGR; CPU resize vs NVDEC CUVID resize)
    C. Sub Stream Native     (768x432 HEVC   -> 768x432 BGR)
  Backends: opencv_cpu, pyav_cpu, pyav_nvdec, ffmpeg_nvdec

Part 2 — Live EZVIZ RTSP Buffer-Drift Experiment (Anti-Lag Proof):
  Simulates a heavy consumer (e.g., 140 ms/frame, slower than the 15 FPS camera = 66.7 ms/frame)
  over 20 seconds on the real EZVIZ CS-TY1 RTSP stream, comparing:
    - Naive cv2.VideoCapture sequential read()  -> accumulates multi-second queue lag
    - LatestFrameRTSPReader (size-1 drop-oldest) -> keeps frame age bounded (~1 frame period)

Outputs:
  - benchmarks/results/b2_decode_results.json
  - benchmarks/results/b2_decode_summary.md
  - benchmarks/results/b2_decode_chart.png
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from rich.console import Console
from rich.table import Table

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ezviz_cv.config import load_camera_config  # noqa: E402
from ezviz_cv.ingest import LatestFrameRTSPReader, create_decoder  # noqa: E402
from ezviz_cv.telemetry import HardwareSampler, latency_stats  # noqa: E402

console = Console()
BACKENDS = ["opencv_cpu", "pyav_cpu", "pyav_nvdec", "ffmpeg_nvdec"]


def find_latest_sample(samples_dir: Path, res_tag: str) -> Path | None:
    candidates = sorted(samples_dir.glob(f"*{res_tag}*.mp4"))
    return candidates[-1] if candidates else None


def bench_offline_backend(
    clip_path: Path,
    backend: str,
    resize_wh: tuple[int, int] | None,
    warmup_frames: int = 30,
    loops: int = 3,
) -> dict[str, Any]:
    """Run offline decode benchmark over multiple passes of a recorded clip."""
    # Warmup pass (not timed)
    warmed = 0
    with create_decoder(backend, str(clip_path), resize_wh=resize_wh) as dec:
        for _ in dec.frames():
            warmed += 1
            if warmed >= warmup_frames:
                break

    latencies_ms: list[float] = []
    out_shape: tuple[int, int] = (0, 0)

    sampler = HardwareSampler(interval_sec=0.05)
    sampler.start()
    t_wall_start = time.perf_counter()

    for _ in range(loops):
        with create_decoder(backend, str(clip_path), resize_wh=resize_wh) as dec:
            for pkt in dec.frames():
                latencies_ms.append(pkt.decode_ms)
                out_shape = (pkt.width, pkt.height)

    wall_sec = time.perf_counter() - t_wall_start
    hw = sampler.stop()

    total_frames = len(latencies_ms)
    fps = total_frames / max(wall_sec, 1e-6)
    lstats = latency_stats(latencies_ms)

    return {
        "backend": backend,
        "clip": clip_path.name,
        "output_resolution": f"{out_shape[0]}x{out_shape[1]}",
        "frames": total_frames,
        "wall_sec": round(wall_sec, 3),
        "throughput_fps": round(fps, 2),
        "latency_ms": lstats,
        "hardware": hw.to_dict(),
    }


def bench_live_drift(
    rtsp_url: str,
    duration_sec: float = 18.0,
    simulated_infer_ms: float = 140.0,
    reader_backend: str = "pyav_nvdec",
) -> dict[str, Any]:
    """Measure latency drift under slow consumer: Naive cv2.VideoCapture vs LatestFrameRTSPReader.

    How drift is measured on live RTSP without requiring synchronized camera NTP clocks:
      Each packet's stream PTS increases according to camera wall-clock capture time.
      After the first frame establishes baseline `(wall_0, pts_0)`:
        `stream_lag_ms(i) = ((wall_i - wall_0) - (pts_i - pts_0)) * 1000`
      A consumer that falls behind the live camera shows linearly growing `stream_lag_ms`,
      whereas a bounded drop-oldest reader stays flat near ~0-70 ms!
    """
    results: dict[str, Any] = {
        "duration_sec": duration_sec,
        "simulated_infer_ms": simulated_infer_ms,
        "naive_opencv": {},
        "bounded_latest_frame": {},
    }

    # --- 1. Naive cv2.VideoCapture sequential loop ---
    console.print(
        f"  [yellow]Running Naive cv2.VideoCapture[/yellow] (simulating {simulated_infer_ms:.0f}ms infer for {duration_sec:.0f}s)..."
    )
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;5000000"
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        results["naive_opencv"] = {"error": "Failed to open live RTSP with OpenCV"}
    else:
        naive_series: list[dict[str, float]] = []
        wall0: float | None = None
        pts0: float | None = None
        t_start = time.monotonic()
        n = 0
        while (time.monotonic() - t_start) < duration_sec:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            now = time.monotonic()
            pts_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if wall0 is None:
                wall0 = now
                pts0 = pts_sec
            elapsed = now - wall0
            # Fallback if OpenCV POS_MSEC isn't advancing monotonically on RTSP:
            # also track effective frame-rate deficit vs 15 fps camera.
            pts_delta = (pts_sec - pts0) if (pts0 is not None and pts_sec > 0) else (n / 15.0)
            lag_ms = max(0.0, (elapsed - pts_delta) * 1000.0)
            naive_series.append(
                {"t_sec": round(elapsed, 2), "lag_ms": round(lag_ms, 1), "frame_idx": n}
            )
            n += 1
            time.sleep(simulated_infer_ms / 1000.0)
        cap.release()
        lags = [p["lag_ms"] for p in naive_series]
        results["naive_opencv"] = {
            "frames_processed": n,
            "final_lag_ms": lags[-1] if lags else 0.0,
            "max_lag_ms": max(lags) if lags else 0.0,
            "lag_stats_ms": latency_stats(lags),
            "series": naive_series,
        }

    # --- 2. LatestFrameRTSPReader (size-1 drop-oldest slot) ---
    console.print(
        f"  [green]Running LatestFrameRTSPReader ({reader_backend})[/green] (simulating {simulated_infer_ms:.0f}ms infer for {duration_sec:.0f}s)..."
    )
    bounded_series: list[dict[str, float]] = []
    frame_ages_ms: list[float] = []
    with LatestFrameRTSPReader(
        source=rtsp_url,
        backend=reader_backend,
        stream_id="ezviz_main",
    ) as reader:
        first_pkt = reader.read(timeout_sec=10.0)
        if first_pkt is None:
            results["bounded_latest_frame"] = {"error": "Timed out waiting for first frame"}
        else:
            wall0 = time.monotonic()
            pts0 = first_pkt.pts_sec
            t_start = wall0
            n = 0
            pkt = first_pkt
            while (time.monotonic() - t_start) < duration_sec:
                now = time.monotonic()
                age_ms = (time.monotonic_ns() - pkt.capture_mono_ns) / 1e6
                frame_ages_ms.append(age_ms)
                elapsed = now - wall0
                if pts0 is not None and pkt.pts_sec is not None:
                    stream_lag_ms = max(0.0, (elapsed - (pkt.pts_sec - pts0)) * 1000.0)
                else:
                    stream_lag_ms = age_ms
                bounded_series.append(
                    {
                        "t_sec": round(elapsed, 2),
                        "lag_ms": round(stream_lag_ms, 1),
                        "frame_age_ms": round(age_ms, 1),
                        "dropped": pkt.dropped_since_last,
                    }
                )
                n += 1
                time.sleep(simulated_infer_ms / 1000.0)
                nxt = reader.read(timeout_sec=5.0)
                if nxt is None:
                    break
                pkt = nxt

            st = reader.stats()
            lags = [p["lag_ms"] for p in bounded_series]
            results["bounded_latest_frame"] = {
                "backend": reader_backend,
                "frames_decoded": st.frames_decoded,
                "frames_processed": n,
                "frames_dropped": st.frames_dropped,
                "final_lag_ms": lags[-1] if lags else 0.0,
                "max_lag_ms": max(lags) if lags else 0.0,
                "lag_stats_ms": latency_stats(lags),
                "frame_age_stats_ms": latency_stats(frame_ages_ms),
                "series": bounded_series,
            }

    return results


def render_charts(report: dict[str, Any], out_png: Path) -> None:
    """Create a publication-grade 2x2 benchmark summary chart."""
    workloads = report["offline_workloads"]
    drift = report.get("live_drift")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=150)
    fig.suptitle(
        "EZVIZ CS-TY1 3MP (HEVC) — Benchmark B2: CPU vs GPU NVDEC & Live RTSP Anti-Drift\n"
        f"Host: {report['system']['gpu']} | {report['system']['cpu']}",
        fontsize=12,
        fontweight="bold",
    )

    colors = {
        "opencv_cpu": "#64748b",
        "pyav_cpu": "#3b82f6",
        "pyav_nvdec": "#10b981",
        "ffmpeg_nvdec": "#f59e0b",
    }
    workload_names = list(workloads.keys())
    x = np.arange(len(workload_names))
    width = 0.19

    # Panel 1: Throughput FPS
    ax = axes[0, 0]
    for idx, b in enumerate(BACKENDS):
        vals = [
            next((r["throughput_fps"] for r in workloads[w] if r["backend"] == b), 0.0)
            for w in workload_names
        ]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=b, color=colors[b])
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + max(vals) * 0.015,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    ax.set_title("1. Max Decode Throughput (FPS, higher is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(workload_names, fontsize=8.5)
    ax.set_ylabel("Frames / sec (FPS)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: P95 Decode Latency (ms)
    ax = axes[0, 1]
    for idx, b in enumerate(BACKENDS):
        vals = [
            next((r["latency_ms"]["p95"] for r in workloads[w] if r["backend"] == b), 0.0)
            for w in workload_names
        ]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=b, color=colors[b])
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + max(vals) * 0.02,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    ax.set_title("2. Decode Latency P95 (ms, lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(workload_names, fontsize=8.5)
    ax.set_ylabel("Latency P95 (ms)")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: CPU % vs NVDEC % on Main Full-Res Workload
    ax = axes[1, 0]
    first_w = workload_names[0]
    rows = workloads[first_w]
    b_labels = [r["backend"] for r in rows]
    cpu_vals = [r["hardware"]["proc_cpu_mean_pct"] for r in rows]
    nvdec_vals = [r["hardware"]["nvdec_util_mean_pct"] for r in rows]
    xi = np.arange(len(b_labels))
    ax.bar(xi - 0.18, cpu_vals, 0.35, label="Process CPU % (multi-core)", color="#ef4444")
    ax.bar(xi + 0.18, nvdec_vals, 0.35, label="GPU NVDEC Util %", color="#10b981")
    for i, (cv, nv) in enumerate(zip(cpu_vals, nvdec_vals)):
        ax.text(i - 0.18, cv + 3, f"{cv:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.18, nv + 3, f"{nv:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"3. CPU vs NVDEC Offload ({first_w})")
    ax.set_xticks(xi)
    ax.set_xticklabels(b_labels, fontsize=8.5)
    ax.set_ylabel("Utilization (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Live RTSP Latency Drift
    ax = axes[1, 1]
    if drift and drift.get("naive_opencv", {}).get("series") and drift.get("bounded_latest_frame", {}).get("series"):
        ns = drift["naive_opencv"]["series"]
        bs = drift["bounded_latest_frame"]["series"]
        ax.plot(
            [p["t_sec"] for p in ns],
            [p["lag_ms"] / 1000.0 for p in ns],
            label="Naive cv2.VideoCapture (unbounded buffer)",
            color="#ef4444",
            linewidth=2.0,
        )
        ax.plot(
            [p["t_sec"] for p in bs],
            [p["lag_ms"] / 1000.0 for p in bs],
            label=f"LatestFrameRTSPReader ({drift['bounded_latest_frame'].get('backend', 'nvdec')})",
            color="#10b981",
            linewidth=2.0,
        )
        ax.set_title(
            f"4. Live RTSP Lag Under {drift['simulated_infer_ms']:.0f}ms Slow Consumer"
        )
        ax.set_xlabel("Elapsed Wall Time (s)")
        ax.set_ylabel("Accumulated Stream Lag (seconds)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "Live RTSP drift test skipped", ha="center", va="center")
        ax.set_title("4. Live RTSP Buffer Drift")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def render_markdown(report: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Benchmark B2 Results: Video Decode (CPU vs NVDEC) & Live RTSP Anti-Drift",
        "",
        f"- **Date:** `{report['timestamp']}`",
        f"- **GPU:** `{report['system']['gpu']}`",
        f"- **CPU:** `{report['system']['cpu']}`",
        f"- **PyTorch / CUDA:** `{report['system']['torch']}`",
        "",
        "## 1. Offline Decode Throughput & Latency (EZVIZ CS-TY1 HEVC Clips)",
        "",
    ]

    for wname, rows in report["offline_workloads"].items():
        lines.append(f"### Workload: {wname}")
        lines.append("")
        lines.append(
            "| Backend | Output | Throughput (FPS) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Proc CPU % | NVDEC % | Peak VRAM (MB) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            ls = r["latency_ms"]
            hw = r["hardware"]
            lines.append(
                f"| `{r['backend']}` | `{r['output_resolution']}` | **{r['throughput_fps']:.1f}** | "
                f"{ls['mean']:.2f} | {ls['p50']:.2f} | {ls['p95']:.2f} | {ls['p99']:.2f} | "
                f"{hw['proc_cpu_mean_pct']:.1f}% | {hw['nvdec_util_mean_pct']:.1f}% | {hw['vram_used_max_mb']:.0f} |"
            )
        lines.append("")

    drift = report.get("live_drift")
    if drift:
        n_res = drift.get("naive_opencv", {})
        b_res = drift.get("bounded_latest_frame", {})
        lines.extend(
            [
                "## 2. Live EZVIZ RTSP Buffer-Drift Test (Anti-Lag Verification)",
                "",
                f"Simulated heavy inference: **`{drift['simulated_infer_ms']:.0f} ms/frame`** (~7.1 FPS) on live **15 FPS** EZVIZ Main Stream over **`{drift['duration_sec']:.0f}s`**.",
                "",
                "| Reader | Frames Processed | Frames Dropped | Final Lag (ms) | Max Lag (ms) | P95 Lag (ms) |",
                "|---|---:|---:|---:|---:|---:|",
                f"| Naive `cv2.VideoCapture` | {n_res.get('frames_processed', 0)} | 0 (buffered!) | **{n_res.get('final_lag_ms', 0):.0f}** | {n_res.get('max_lag_ms', 0):.0f} | {n_res.get('lag_stats_ms', {}).get('p95', 0):.0f} |",
                f"| `LatestFrameRTSPReader` (`{b_res.get('backend', '-')}`) | {b_res.get('frames_processed', 0)} | {b_res.get('frames_dropped', 0)} | **{b_res.get('final_lag_ms', 0):.0f}** | {b_res.get('max_lag_ms', 0):.0f} | {b_res.get('lag_stats_ms', {}).get('p95', 0):.0f} |",
                "",
            ]
        )

    lines.append("![Benchmark B2 Chart](b2_decode_chart.png)")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def get_system_info() -> dict[str, str]:
    gpu = "unknown"
    torch_info = "not installed"
    try:
        import torch

        torch_info = f"torch {torch.__version__} (cuda={torch.version.cuda}, avail={torch.cuda.is_available()})"
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    cpu = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return {"gpu": gpu, "cpu": cpu, "os": platform.platform(), "torch": torch_info}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark B2: CPU vs NVDEC Decode & Live Drift.")
    parser.add_argument("--loops", type=int, default=3, help="Passes per clip (default: 3 = ~900 frames)")
    parser.add_argument("--skip-live", action="store_true", help="Skip live RTSP drift test")
    parser.add_argument("--drift-seconds", type=float, default=18.0, help="Duration of live drift test")
    parser.add_argument("--infer-ms", type=float, default=140.0, help="Simulated slow consumer ms")
    args = parser.parse_args()

    samples_dir = REPO_ROOT / "data" / "samples"
    main_clip = find_latest_sample(samples_dir, "2304x1296")
    sub_clip = find_latest_sample(samples_dir, "768x432")
    if main_clip is None or sub_clip is None:
        console.print("[red]Missing sample clips in data/samples/. Run Phase 0 probe first.[/red]")
        return 1

    sys_info = get_system_info()
    console.print(f"[bold cyan]Benchmark B2[/bold cyan] | GPU: {sys_info['gpu']} | {sys_info['torch']}")

    workloads_spec: list[tuple[str, Path, tuple[int, int] | None]] = [
        ("Main 2K Full\n(2304x1296)", main_clip, None),
        ("Main 2K -> 640x360\n(Downscale)", main_clip, (640, 360)),
        ("Sub Native\n(768x432)", sub_clip, None),
    ]

    offline_results: dict[str, list[dict[str, Any]]] = {}

    for wname, clip, resize_wh in workloads_spec:
        clean_name = wname.replace("\n", " ")
        console.print(f"\n[bold]>>> Workload: {clean_name}[/bold] ({clip.name}, {args.loops} loops)")
        rows = []
        for backend in BACKENDS:
            try:
                res = bench_offline_backend(
                    clip_path=clip,
                    backend=backend,
                    resize_wh=resize_wh,
                    loops=args.loops,
                )
                rows.append(res)
                console.print(
                    f"  {backend:14s} | {res['throughput_fps']:7.1f} FPS | "
                    f"P50={res['latency_ms']['p50']:5.2f}ms P95={res['latency_ms']['p95']:5.2f}ms | "
                    f"CPU={res['hardware']['proc_cpu_mean_pct']:5.1f}% | "
                    f"NVDEC={res['hardware']['nvdec_util_mean_pct']:4.1f}%"
                )
            except Exception as exc:
                console.print(f"  [red]{backend:14s} FAILED:[/red] {exc}")
        offline_results[wname] = rows

    live_drift = None
    if not args.skip_live:
        cfg = load_camera_config()
        if cfg.password:
            console.print(
                f"\n[bold]>>> Live EZVIZ RTSP Drift Test[/bold] ({cfg.masked_rtsp_url('main')})"
            )
            live_drift = bench_live_drift(
                rtsp_url=cfg.rtsp_url("main"),
                duration_sec=args.drift_seconds,
                simulated_infer_ms=args.infer_ms,
                reader_backend="pyav_nvdec",
            )
            n_lag = live_drift["naive_opencv"].get("final_lag_ms", 0)
            b_lag = live_drift["bounded_latest_frame"].get("final_lag_ms", 0)
            b_drop = live_drift["bounded_latest_frame"].get("frames_dropped", 0)
            console.print(
                f"  Result: Naive final lag = [red]{n_lag:.0f} ms[/red] vs "
                f"Bounded LatestFrame final lag = [green]{b_lag:.0f} ms[/green] (dropped {b_drop} stale frames)"
            )
        else:
            console.print("[yellow]Skipping live drift test: EZVIZ_PASSWORD not set in .env[/yellow]")

    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now().isoformat(),
        "system": sys_info,
        "offline_workloads": {k.replace("\n", " "): v for k, v in offline_results.items()},
        "live_drift": live_drift,
    }
    json_path = out_dir / "b2_decode_results.json"
    md_path = out_dir / "b2_decode_summary.md"
    png_path = out_dir / "b2_decode_chart.png"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_markdown(report, md_path)
    # Use multi-line labels for readable chart x-axis
    chart_report = dict(report)
    chart_report["offline_workloads"] = offline_results
    render_charts(chart_report, png_path)

    table = Table(title="Benchmark B2 Artifacts")
    table.add_column("Artifact")
    table.add_column("Path")
    table.add_row("JSON", str(json_path))
    table.add_row("Markdown", str(md_path))
    table.add_row("Chart PNG", str(png_path))
    console.print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())

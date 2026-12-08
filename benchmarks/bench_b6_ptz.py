#!/usr/bin/env python3
"""Benchmark B6: Active PTZ Closed-Loop Latency & Controller Stability on EZVIZ CS-TY1.

Part 1 — Real Physical Hardware Measurement (Live EZVIZ CS-TY1):
  Measures across N alternating right/left safe pulses (returning camera to home):
    - ONVIF Move RPC latency (ms)
    - ONVIF Stop RPC latency (ms)
    - Command-to-Visual-Motion latency (ms): elapsed time from sending ONVIF
      ContinuousMove until Farneback optical flow on the live RTSP stream crosses
      motion onset threshold (captures RPC + motor inertia + HEVC encode + Wi-Fi + NVDEC!).

Part 2 — Closed-Loop Control Stability Study (Parameterized by Measured Hardware Delay):
  Compares Raw Proportional Control (no dead-zone, no damping) vs Tuned Dead-Zone
  PD Controller (`PTZTrackingController`) on a walking target step/ramp trajectory
  using the exact measured physical lag from Part 1, measuring:
    - Mean Absolute Centering Error (% frame half-width)
    - Oscillation / Direction-Flip Count
    - Motor Duty Cycle (% time motor commanded)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from rich.console import Console

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ezviz_cv.config import load_camera_config  # noqa: E402
from ezviz_cv.ingest import LatestFrameRTSPReader  # noqa: E402
from ezviz_cv.ptz import ONVIFPTZClient, PTZControlConfig, PTZTrackingController  # noqa: E402
from ezviz_cv.telemetry import latency_stats  # noqa: E402
from ezviz_cv.tracking import Track  # noqa: E402

console = Console()


def compute_horizontal_flow_px(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Estimate global horizontal pixel shift via Farneback optical flow (downscaled)."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=2,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    # Median horizontal flow across frame gives clean camera-pan signature robust to noise
    return float(np.median(flow[..., 0]))


def measure_real_ptz_latency(
    rtsp_url: str,
    ip: str,
    user: str,
    password: str,
    onvif_port: int = 80,
    trials: int = 6,
    pulse_sec: float = 0.45,
    speed: float = 0.30,
    decode_backend: str = "ffmpeg_nvdec",
) -> dict[str, Any]:
    """Measure ONVIF RPC latency and Command-to-Visual-Motion latency on live EZVIZ CS-TY1."""
    ptz = ONVIFPTZClient(ip=ip, user=user, password=password, port=onvif_port).connect()
    reader = LatestFrameRTSPReader(
        source=rtsp_url,
        backend=decode_backend,
        stream_id="ptz_bench",
        resize_wh=(320, 180),
    ).start()

    trials_data: list[dict[str, Any]] = []
    try:
        # Wait for stream warmup & baseline static optical flow
        console.print("  Warming up live RTSP stream & calibrating static optical-flow noise floor...")
        prev_gray: np.ndarray | None = None
        noise_samples: list[float] = []
        t_warm = time.monotonic() + 3.0
        while time.monotonic() < t_warm:
            pkt = reader.read(timeout_sec=3.0)
            if pkt is None:
                continue
            gray = cv2.cvtColor(pkt.frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                noise_samples.append(abs(compute_horizontal_flow_px(prev_gray, gray)))
            prev_gray = gray

        noise_floor = float(np.percentile(noise_samples, 95)) if noise_samples else 0.05
        motion_thresh = max(0.35, noise_floor * 5.0)
        console.print(
            f"  Static flow noise P95 = {noise_floor:.3f} px/frame -> onset threshold = {motion_thresh:.2f} px/frame"
        )

        # Even number of alternating right/left trials keeps camera centered at home
        for i in range(trials):
            direction = 1.0 if (i % 2 == 0) else -1.0
            vx = direction * speed

            # Ensure still frame before command
            pkt = reader.read(timeout_sec=2.0)
            if pkt is not None:
                prev_gray = cv2.cvtColor(pkt.frame, cv2.COLOR_BGR2GRAY)

            t_send = time.perf_counter()
            move_rpc_ms = ptz.move_sync(vx, 0.0)

            motion_seen_ms: float | None = None
            peak_flow = 0.0
            stop_sent = False
            stop_rpc_ms = 0.0
            flow_trace: list[dict[str, float]] = []

            t_trial_end = t_send + pulse_sec + 1.8
            while time.perf_counter() < t_trial_end:
                now = time.perf_counter()
                if not stop_sent and (now - t_send) >= pulse_sec:
                    stop_rpc_ms = ptz.stop_sync()
                    stop_sent = True

                pkt = reader.read(timeout_sec=0.15)
                if pkt is None:
                    continue
                gray = cv2.cvtColor(pkt.frame, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    dx = compute_horizontal_flow_px(prev_gray, gray)
                    abs_dx = abs(dx)
                    elapsed_ms = (time.perf_counter() - t_send) * 1000.0
                    flow_trace.append({"t_ms": round(elapsed_ms, 1), "dx_px": round(dx, 3)})
                    if abs_dx > peak_flow:
                        peak_flow = abs_dx
                    if motion_seen_ms is None and abs_dx >= motion_thresh:
                        motion_seen_ms = elapsed_ms
                prev_gray = gray

            if not stop_sent:
                stop_rpc_ms = ptz.stop_sync()

            trial_rec = {
                "trial": i + 1,
                "direction": "right" if direction > 0 else "left",
                "vx": vx,
                "move_rpc_ms": round(move_rpc_ms, 1),
                "stop_rpc_ms": round(stop_rpc_ms, 1),
                "cmd_to_visual_motion_ms": round(motion_seen_ms, 1) if motion_seen_ms else None,
                "peak_flow_px": round(peak_flow, 2),
                "trace": flow_trace,
            }
            trials_data.append(trial_rec)
            console.print(
                f"  Trial {i+1}/{trials} ({trial_rec['direction']:5s}) | "
                f"Move RPC={move_rpc_ms:5.1f}ms | Stop RPC={stop_rpc_ms:5.1f}ms | "
                f"Cmd->VisualMotion={trial_rec['cmd_to_visual_motion_ms']} ms | "
                f"PeakFlow={peak_flow:.2f} px"
            )
            time.sleep(0.6)
    finally:
        ptz.close()
        reader.stop()

    move_rpcs = [t["move_rpc_ms"] for t in trials_data]
    stop_rpcs = [t["stop_rpc_ms"] for t in trials_data]
    vis_lats = [t["cmd_to_visual_motion_ms"] for t in trials_data if t["cmd_to_visual_motion_ms"] is not None]

    return {
        "trials_count": trials,
        "noise_floor_px": round(noise_floor, 4),
        "motion_thresh_px": round(motion_thresh, 3),
        "move_rpc_stats_ms": latency_stats(move_rpcs),
        "stop_rpc_stats_ms": latency_stats(stop_rpcs),
        "cmd_to_visual_motion_stats_ms": latency_stats(vis_lats),
        "trials": trials_data,
    }


def simulate_controller_comparison(hardware_delay_ms: float) -> dict[str, Any]:
    """Compare Naive Proportional vs Tuned Dead-Zone PD under measured EZVIZ hardware delay.

    Simulates a 15 FPS camera observing a target stepping from center (0.0) to +0.65
    normalized frame offset at t=1.0s, holding, then walking to -0.50 at t=5.0s.
    """
    fps = 15.0
    dt = 1.0 / fps
    total_sec = 10.0
    steps = int(total_sec * fps)
    delay_steps = max(1, int(round((hardware_delay_ms / 1000.0) * fps)))
    pan_gain_per_sec = 0.85  # camera normalized FOV units per second at vx=1.0

    def target_world_x(t: float) -> float:
        if t < 1.0:
            return 0.0
        if t < 5.0:
            return 0.65
        return -0.50

    def run_sim(name: str, cfg: PTZControlConfig) -> dict[str, Any]:
        ctrl = PTZTrackingController(cfg)
        cam_x = 0.0
        cmd_pipe = [0.0] * delay_steps
        active_vx = 0.0
        pulse_remaining = 0.0

        errs: list[float] = []
        vxs: list[float] = []
        times: list[float] = []
        flips = 0
        last_nonzero_sign = 0
        motor_active_steps = 0

        for k in range(steps):
            t = k * dt
            wx = target_world_x(t)
            # Target position in camera image coordinates (normalized [-1, 1])
            err_x = wx - cam_x
            cx_px = 320.0 + err_x * 320.0
            tr = Track(
                track_id=1,
                xyxy=(cx_px - 30.0, 120.0, cx_px + 30.0, 260.0),
                conf=0.9,
                class_id=0,
                label="person",
            )
            dec = ctrl.compute([tr], (640, 360), t)
            if dec.action == "move":
                active_vx = dec.vx
                pulse_remaining = cfg.pulse_sec if cfg.pulse_sec > 0 else 999.0
                sign = 1 if dec.vx > 0 else -1
                if last_nonzero_sign != 0 and sign != last_nonzero_sign:
                    flips += 1
                last_nonzero_sign = sign
            elif dec.action == "stop":
                active_vx = 0.0
                pulse_remaining = 0.0

            if pulse_remaining > 0 and cfg.pulse_sec > 0:
                pulse_remaining -= dt
                if pulse_remaining <= 0:
                    active_vx = 0.0

            # Push into hardware delay pipeline
            cmd_pipe.append(active_vx)
            applied_vx = cmd_pipe.pop(0)
            if abs(applied_vx) > 1e-4:
                motor_active_steps += 1
            cam_x += applied_vx * pan_gain_per_sec * dt

            times.append(round(t, 2))
            errs.append(round(err_x, 4))
            vxs.append(round(applied_vx, 3))

        abs_errs = [abs(e) for e in errs]
        return {
            "name": name,
            "mae_norm": round(float(np.mean(abs_errs)), 4),
            "p95_err_norm": round(float(np.percentile(abs_errs, 95)), 4),
            "direction_flips": flips,
            "motor_duty_pct": round(100.0 * motor_active_steps / steps, 1),
            "times": times,
            "errors": errs,
            "velocities": vxs,
        }

    naive_cfg = PTZControlConfig(
        deadzone_x=0.01,
        kp_x=1.40,
        kd_x=0.0,
        max_speed_x=0.80,
        min_cmd_interval_sec=0.0,
        pulse_sec=0.0,
    )
    tuned_cfg = PTZControlConfig(
        deadzone_x=0.12,
        kp_x=0.55,
        kd_x=0.08,
        max_speed_x=0.45,
        min_cmd_interval_sec=0.22,
        pulse_sec=0.18,
    )
    return {
        "hardware_delay_ms": round(hardware_delay_ms, 1),
        "naive_proportional": run_sim("Naive P (No Dead-Zone / No Pulse)", naive_cfg),
        "tuned_deadzone_pd": run_sim("Tuned Dead-Zone PD (Pulse-Damped)", tuned_cfg),
    }


def render_charts(report: dict[str, Any], out_png: Path) -> None:
    hw = report["hardware_latency"]
    sim = report["controller_sim"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=150)
    fig.suptitle(
        "Benchmark B6: EZVIZ CS-TY1 Local ONVIF PTZ Latency & Closed-Loop Damping",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Real physical latency breakdown across trials
    ax = axes[0]
    trials = hw["trials"]
    x = np.arange(len(trials))
    w = 0.26
    m_rpc = [t["move_rpc_ms"] for t in trials]
    s_rpc = [t["stop_rpc_ms"] for t in trials]
    vis = [t["cmd_to_visual_motion_ms"] or 0.0 for t in trials]
    ax.bar(x - w, m_rpc, w, label="ONVIF Move RPC", color="#3b82f6")
    ax.bar(x, s_rpc, w, label="ONVIF Stop RPC", color="#10b981")
    ax.bar(x + w, vis, w, label="Cmd -> Visual Motion (Optical Flow)", color="#f59e0b")
    for i, v in enumerate(vis):
        if v > 0:
            ax.text(i + w, v + 12, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("1. Live Physical PTZ Latency per Trial (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{t['trial']} ({t['direction'][0].upper()})" for t in trials])
    ax.set_ylabel("Latency (ms)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Closed-loop step response (Naive P vs Tuned Dead-Zone PD)
    ax = axes[1]
    n = sim["naive_proportional"]
    t = sim["tuned_deadzone_pd"]
    ax.axhspan(-0.12, 0.12, color="#10b981", alpha=0.12, label="Dead-Zone (±12%)")
    ax.plot(
        n["times"],
        n["errors"],
        color="#ef4444",
        linewidth=1.8,
        alpha=0.85,
        label=f"Naive P (flips={n['direction_flips']}, duty={n['motor_duty_pct']}%)",
    )
    ax.plot(
        t["times"],
        t["errors"],
        color="#10b981",
        linewidth=2.2,
        label=f"Tuned Dead-Zone PD (flips={t['direction_flips']}, duty={t['motor_duty_pct']}%)",
    )
    ax.axhline(0.0, color="#64748b", linestyle=":", alpha=0.7)
    ax.set_title(
        f"2. Closed-Loop Tracking Stability (Measured Delay = {sim['hardware_delay_ms']:.0f} ms)"
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Centering Error ([-1, +1])")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def render_markdown(report: dict[str, Any], out_md: Path) -> None:
    hw = report["hardware_latency"]
    sim = report["controller_sim"]
    n = sim["naive_proportional"]
    t = sim["tuned_deadzone_pd"]
    lines = [
        "# Benchmark B6 Results: Local ONVIF PTZ Latency & Controller Stability",
        "",
        f"- **Date:** `{report['timestamp']}`",
        f"- **Camera:** EZVIZ `CS-TY1-R105-1L3WF` (Local ONVIF Port 80 + RTSP HEVC via `ffmpeg_nvdec`)",
        "",
        "## 1. Real Physical PTZ Latency (Live Optical-Flow Measurement)",
        "",
        "| Metric | Mean (ms) | P50 (ms) | P95 (ms) | Max (ms) |",
        "|---|---:|---:|---:|---:|",
        f"| ONVIF `ContinuousMove` RPC | {hw['move_rpc_stats_ms']['mean']:.1f} | **{hw['move_rpc_stats_ms']['p50']:.1f}** | {hw['move_rpc_stats_ms']['p95']:.1f} | {hw['move_rpc_stats_ms']['max']:.1f} |",
        f"| ONVIF `Stop` RPC | {hw['stop_rpc_stats_ms']['mean']:.1f} | **{hw['stop_rpc_stats_ms']['p50']:.1f}** | {hw['stop_rpc_stats_ms']['p95']:.1f} | {hw['stop_rpc_stats_ms']['max']:.1f} |",
        f"| **Command → Visual Motion (End-to-End)** | {hw['cmd_to_visual_motion_stats_ms']['mean']:.1f} | **{hw['cmd_to_visual_motion_stats_ms']['p50']:.1f}** | {hw['cmd_to_visual_motion_stats_ms']['p95']:.1f} | {hw['cmd_to_visual_motion_stats_ms']['max']:.1f} |",
        "",
        f"*(Static optical-flow noise P95 = `{hw['noise_floor_px']} px/frame`; motion onset threshold = `{hw['motion_thresh_px']} px/frame`.)*",
        "",
        "## 2. Closed-Loop Control Stability (Using Measured Hardware Delay)",
        "",
        "| Controller | Mean Abs Error | Direction Flips (Oscillation) | Motor Duty Cycle |",
        "|---|---:|---:|---:|",
        f"| `{n['name']}` | {n['mae_norm']:.3f} | **{n['direction_flips']}** | {n['motor_duty_pct']:.1f}% |",
        f"| `{t['name']}` | **{t['mae_norm']:.3f}** | **{t['direction_flips']}** | **{t['motor_duty_pct']:.1f}%** |",
        "",
        "![Benchmark B6 Chart](b6_ptz_chart.png)",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark B6: Live ONVIF PTZ Latency & Stability.")
    parser.add_argument("--trials", type=int, default=6, help="Even number of alternating right/left nudges")
    parser.add_argument("--pulse-sec", type=float, default=0.45)
    parser.add_argument("--speed", type=float, default=0.30)
    parser.add_argument("--decode-backend", default="pyav_cpu", choices=["pyav_cpu", "ffmpeg_nvdec", "pyav_nvdec"])
    args = parser.parse_args()

    cfg = load_camera_config()
    if not cfg.password:
        console.print("[red]Missing EZVIZ_PASSWORD in .env[/red]")
        return 2

    console.print(
        f"[bold cyan]Benchmark B6[/bold cyan] | Live ONVIF PTZ Optical-Flow Latency on {cfg.ip} ({args.decode_backend})"
    )
    hw_res = measure_real_ptz_latency(
        rtsp_url=cfg.rtsp_url("main"),
        ip=cfg.ip,
        user=cfg.user,
        password=cfg.password,
        onvif_port=cfg.onvif_port,
        trials=args.trials,
        pulse_sec=args.pulse_sec,
        speed=args.speed,
        decode_backend=args.decode_backend,
    )
    measured_delay = hw_res["cmd_to_visual_motion_stats_ms"]["p50"] or 500.0
    sim_res = simulate_controller_comparison(measured_delay)

    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now().isoformat(),
        "hardware_latency": hw_res,
        "controller_sim": sim_res,
    }
    (out_dir / "b6_ptz_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_markdown(report, out_dir / "b6_ptz_summary.md")
    render_charts(report, out_dir / "b6_ptz_chart.png")
    console.print("\n[bold green]Saved Benchmark B6 JSON, Markdown & Chart PNG![/bold green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

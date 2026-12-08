#!/usr/bin/env python3
"""Benchmark B5: Real-World Evaluation — Daylight vs IR Night Vision (EZVIZ CS-TY1).

Compares detection confidence, quantization fidelity (FP32 vs TensorRT FP16 / INT8),
confidence threshold sensitivity, and ByteTrack temporal stability across real
EZVIZ CS-TY1 Daylight vs Monochrome IR Night Vision HEVC clips.

Usage:
  1. Record a night IR clip after turning off the lights:
       python scripts/probe_camera.py --record-seconds 30 --tag night_ir

  2. Run Benchmark B5 (auto-discovers latest day & night_ir 2304x1296 clips):
       python benchmarks/bench_b5_day_vs_ir.py

  3. Or pass explicit clip paths:
       python benchmarks/bench_b5_day_vs_ir.py \\
         --day-clip data/samples/day_2304x1296_hevc_*.mp4 \\
         --night-clip data/samples/night_ir_2304x1296_hevc_*.mp4
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
from rich.console import Console
from rich.table import Table

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ezviz_cv.inference import Detection, create_detector  # noqa: E402
from ezviz_cv.ingest import create_decoder  # noqa: E402
from ezviz_cv.telemetry import latency_stats  # noqa: E402
from ezviz_cv.tracking import ByteTracker  # noqa: E402

console = Console()

IR_CHROMA_SPREAD_THRESHOLD = 8.0
CONF_THRESHOLDS = (0.25, 0.35, 0.50, 0.65)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def compute_agreement_vs_ref(
    ref_preds: list[list[Detection]],
    cand_preds: list[list[Detection]],
    iou_thresh: float = 0.5,
    conf_min: float = 0.25,
    target_label: str | None = None,
) -> dict[str, Any]:
    """Measure precision, recall, F1, and mean IoU relative to PyTorch FP32 reference."""
    tp = 0
    fp = 0
    fn = 0
    matched_ious: list[float] = []
    ref_total = 0
    cand_total = 0

    for r_raw, c_raw in zip(ref_preds, cand_preds):
        r_list = [
            d for d in r_raw if d.conf >= conf_min and (target_label is None or d.label == target_label)
        ]
        c_list = [
            d for d in c_raw if d.conf >= conf_min and (target_label is None or d.label == target_label)
        ]
        ref_total += len(r_list)
        cand_total += len(c_list)

        used_r: set[int] = set()
        for cd in c_list:
            best_iou = 0.0
            best_idx = -1
            for ri, rd in enumerate(r_list):
                if ri in used_r or rd.class_id != cd.class_id:
                    continue
                iou = _box_iou(rd.xyxy, cd.xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = ri
            if best_iou >= iou_thresh and best_idx >= 0:
                tp += 1
                used_r.add(best_idx)
                matched_ious.append(best_iou)
            else:
                fp += 1
        fn += len(r_list) - len(used_r)

    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if ref_total == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if cand_total == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision_vs_fp32": round(prec, 4),
        "recall_vs_fp32": round(rec, 4),
        "f1_vs_fp32": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "ref_total_dets": ref_total,
        "cand_total_dets": cand_total,
    }


def analyze_image_domain(frames: list[np.ndarray]) -> dict[str, Any]:
    """Compute luma, RGB chroma spread (IR detector), and Laplacian sharpness diagnostics."""
    sample_idx = np.linspace(0, len(frames) - 1, min(60, len(frames)), dtype=int)
    luma_means: list[float] = []
    luma_stds: list[float] = []
    chroma_spreads: list[float] = []
    sharpness_vals: list[float] = []

    for i in sample_idx:
        fr = frames[int(i)]
        small = cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA) if fr.shape[1] > 640 else fr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        luma_means.append(float(np.mean(gray)))
        luma_stds.append(float(np.std(gray)))

        chroma = np.max(small.astype(np.float32), axis=2) - np.min(small.astype(np.float32), axis=2)
        spread = float(np.mean(chroma))
        chroma_spreads.append(spread)

        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_vals.append(lap_var)

    mean_spread = float(np.mean(chroma_spreads)) if chroma_spreads else 0.0
    return {
        "mean_luma": round(float(np.mean(luma_means)), 2),
        "std_luma": round(float(np.mean(luma_stds)), 2),
        "rgb_chroma_spread": round(mean_spread, 3),
        "is_monochrome_ir": mean_spread < IR_CHROMA_SPREAD_THRESHOLD,
        "laplacian_sharpness": round(float(np.mean(sharpness_vals)), 2),
    }


def load_clip_frames(
    clip_path: Path,
    decode_backend: str = "pyav_nvdec",
    max_frames: int = 450,
    resize_wh: tuple[int, int] | None = None,
) -> tuple[list[np.ndarray], float]:
    """Decode frames from an HEVC clip and estimate nominal FPS."""
    frames: list[np.ndarray] = []
    with create_decoder(decode_backend, str(clip_path), resize_wh=resize_wh) as dec:
        for pkt in dec.frames():
            frames.append(pkt.frame)
            if max_frames > 0 and len(frames) >= max_frames:
                break
    fps = 15.0
    cap = cv2.VideoCapture(str(clip_path))
    if cap.isOpened():
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        if raw_fps and 1.0 <= raw_fps <= 120.0:
            fps = float(raw_fps)
        cap.release()
    return frames, fps


def evaluate_tracking(
    preds_per_frame: list[list[Detection]],
    fps: float,
    high_thresh: float = 0.35,
    low_thresh: float = 0.15,
    target_label: str = "person",
) -> dict[str, Any]:
    """Run ByteTracker on per-frame detections and quantify temporal track stability."""
    tracker = ByteTracker(high_thresh=high_thresh, low_thresh=low_thresh, min_hits=2)
    track_spans: dict[int, int] = {}
    active_counts: list[int] = []
    dt = 1.0 / max(fps, 1.0)

    for frame_idx, dets in enumerate(preds_per_frame):
        target_dets = [d for d in dets if d.label == target_label]
        tracks = tracker.update(target_dets, timestamp=frame_idx * dt)
        active_counts.append(len(tracks))
        for tr in tracks:
            track_spans[tr.track_id] = track_spans.get(tr.track_id, 0) + 1

    unique_ids = len(track_spans)
    spans = list(track_spans.values())
    frames_with_track = sum(1 for c in active_counts if c > 0)
    mean_active = float(np.mean(active_counts)) if active_counts else 0.0
    diffs = np.abs(np.diff(active_counts)) if len(active_counts) > 1 else np.asarray([0.0])
    # Excess track creations relative to average simultaneous targets (fragmentation proxy)
    avg_simultaneous = float(np.mean([c for c in active_counts if c > 0])) if frames_with_track else 0.0
    fragmentation = (unique_ids / avg_simultaneous) if avg_simultaneous > 0 else 0.0

    return {
        "unique_track_ids": unique_ids,
        "frames_with_track": frames_with_track,
        "track_coverage_pct": round(100.0 * frames_with_track / max(len(preds_per_frame), 1), 2),
        "mean_active_tracks": round(mean_active, 3),
        "mean_track_lifespan_frames": round(float(np.mean(spans)), 2) if spans else 0.0,
        "max_track_lifespan_frames": int(max(spans)) if spans else 0,
        "fragmentation_ratio": round(fragmentation, 3),
        "count_jitter_mean": round(float(np.mean(diffs)), 4),
    }


def summarize_detections(
    preds_per_frame: list[list[Detection]],
    eval_conf: float = 0.25,
    target_label: str = "person",
) -> dict[str, Any]:
    """Summarize detection counts, confidence distributions, and threshold sensitivity."""
    n_frames = max(len(preds_per_frame), 1)
    all_confs: list[float] = []
    target_confs: list[float] = []
    frames_with_target = 0
    class_counts: Counter[str] = Counter()

    for dets in preds_per_frame:
        has_target = False
        for d in dets:
            if d.conf >= eval_conf:
                all_confs.append(d.conf)
                class_counts[d.label] += 1
                if d.label == target_label:
                    target_confs.append(d.conf)
                    has_target = True
        if has_target:
            frames_with_target += 1

    threshold_sweep: dict[str, dict[str, float]] = {}
    for th in CONF_THRESHOLDS:
        t_dets = 0
        t_frames = 0
        all_d = 0
        for dets in preds_per_frame:
            all_d += sum(1 for d in dets if d.conf >= th)
            n_t = sum(1 for d in dets if d.conf >= th and d.label == target_label)
            t_dets += n_t
            if n_t > 0:
                t_frames += 1
        threshold_sweep[f"{th:.2f}"] = {
            "all_dets_per_frame": round(all_d / n_frames, 3),
            "target_dets_per_frame": round(t_dets / n_frames, 3),
            "target_frame_rate_pct": round(100.0 * t_frames / n_frames, 2),
        }

    def _conf_stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"count": 0, "mean": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
        }

    return {
        "eval_conf": eval_conf,
        "total_detections": len(all_confs),
        "dets_per_frame": round(len(all_confs) / n_frames, 3),
        "target_label": target_label,
        "target_frame_presence_pct": round(100.0 * frames_with_target / n_frames, 2),
        "all_conf": _conf_stats(all_confs),
        "target_conf": _conf_stats(target_confs),
        "top_classes": dict(class_counts.most_common(6)),
        "threshold_sweep": threshold_sweep,
    }


def evaluate_condition(
    condition_name: str,
    clip_path: Path,
    backends_spec: list[tuple[str, Path]],
    decode_backend: str,
    max_frames: int,
    eval_conf: float,
    target_label: str,
) -> dict[str, Any]:
    console.print(f"\n[bold cyan]Condition: {condition_name}[/bold cyan] | Clip: {clip_path.name}")
    frames, fps = load_clip_frames(clip_path, decode_backend=decode_backend, max_frames=max_frames)
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {clip_path}")

    domain = analyze_image_domain(frames)
    mode_tag = "MONOCHROME IR" if domain["is_monochrome_ir"] else "COLOR DAYLIGHT"
    console.print(
        f"  Frames={len(frames)} @ {fps:.1f}fps ({frames[0].shape[1]}x{frames[0].shape[0]}) | "
        f"Luma={domain['mean_luma']:.1f} | ChromaSpread={domain['rgb_chroma_spread']:.2f} ({mode_tag}) | "
        f"Sharpness={domain['laplacian_sharpness']:.1f}"
    )

    backend_reports: dict[str, Any] = {}
    ref_preds: list[list[Detection]] | None = None

    for backend, model_path in backends_spec:
        torch.cuda.empty_cache()
        gc.collect()

        # Run at low_thresh=0.15 so both ByteTrack two-stage matching and conf sweeps are accurate
        det = create_detector(backend, model_path, imgsz=640, conf_thres=0.15)
        det.warmup(batch_size=1, iters=30)

        preds: list[list[Detection]] = []
        infer_lat_ms: list[float] = []
        for fr in frames:
            t0 = time.perf_counter()
            out = det.predict([fr])
            infer_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            preds.append(out.detections[0] if out.detections else [])

        det_summary = summarize_detections(preds, eval_conf=eval_conf, target_label=target_label)
        trk_summary = evaluate_tracking(
            preds, fps=fps, high_thresh=max(eval_conf, 0.35), low_thresh=0.15, target_label=target_label
        )
        lstats = latency_stats(infer_lat_ms)

        if ref_preds is None:
            ref_preds = preds
            parity_all = {
                "precision_vs_fp32": 1.0,
                "recall_vs_fp32": 1.0,
                "f1_vs_fp32": 1.0,
                "mean_iou": 1.0,
                "ref_total_dets": det_summary["total_detections"],
                "cand_total_dets": det_summary["total_detections"],
            }
            parity_target = {
                "precision_vs_fp32": 1.0,
                "recall_vs_fp32": 1.0,
                "f1_vs_fp32": 1.0,
                "mean_iou": 1.0,
                "ref_total_dets": det_summary["target_conf"]["count"],
                "cand_total_dets": det_summary["target_conf"]["count"],
            }
        else:
            parity_all = compute_agreement_vs_ref(ref_preds, preds, conf_min=eval_conf)
            parity_target = compute_agreement_vs_ref(
                ref_preds, preds, conf_min=eval_conf, target_label=target_label
            )

        backend_reports[backend] = {
            "model_file": model_path.name,
            "latency_ms": lstats,
            "detections": det_summary,
            "tracking": trk_summary,
            "parity_all_vs_fp32": parity_all,
            "parity_target_vs_fp32": parity_target,
        }
        console.print(
            f"  {backend:15s} | {target_label} presence={det_summary['target_frame_presence_pct']:5.1f}% | "
            f"conf P50={det_summary['target_conf']['p50']:.3f} | "
            f"F1(all)={parity_all['f1_vs_fp32']*100:5.1f}% IoU={parity_all['mean_iou']:.3f} | "
            f"Tracks={trk_summary['unique_track_ids']:2d} (span={trk_summary['mean_track_lifespan_frames']:.1f}f) | "
            f"P50={lstats['p50']:.2f}ms"
        )

        del det
        torch.cuda.empty_cache()
        gc.collect()

    return {
        "condition": condition_name,
        "clip": clip_path.name,
        "frames_evaluated": len(frames),
        "fps": round(fps, 2),
        "resolution": f"{frames[0].shape[1]}x{frames[0].shape[0]}",
        "domain": domain,
        "backends": backend_reports,
    }


def render_charts(report: dict[str, Any], out_png: Path) -> None:
    conditions = list(report["conditions"].keys())
    target_label = report["target_label"]
    cond_colors = {
        "daylight": "#f59e0b",
        "night_ir": "#3b82f6",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.8), dpi=150, constrained_layout=True)
    fig.suptitle(
        f"Benchmark B5: Daylight vs IR Night Vision Evaluation (EZVIZ CS-TY1 HEVC)\n"
        f"GPU: {report['gpu']} | Primary Backend: tensorrt_fp16 vs pytorch_fp32",
        fontsize=11.5,
        fontweight="bold",
    )

    # Panel 1: Image Signal Diagnostics & Target Confidence (TRT FP16)
    ax = axes[0, 0]
    x = np.arange(len(conditions))
    w = 0.28
    luma_vals = [report["conditions"][c]["domain"]["mean_luma"] for c in conditions]
    chroma_vals = [report["conditions"][c]["domain"]["rgb_chroma_spread"] for c in conditions]
    conf_p50_pct = [
        report["conditions"][c]["backends"]["tensorrt_fp16"]["detections"]["target_conf"]["p50"] * 100.0
        for c in conditions
    ]
    ax.bar(x - w, luma_vals, w, label="Mean Luma (0-255)", color="#64748b")
    ax.bar(x, chroma_vals, w, label="RGB Chroma Spread (<8 = IR)", color="#8b5cf6")
    ax.bar(x + w, conf_p50_pct, w, label=f"{target_label} Conf P50 (%)", color="#10b981")
    ax.axhline(IR_CHROMA_SPREAD_THRESHOLD, linestyle="--", color="#ef4444", alpha=0.7, label="IR Threshold (8.0)")
    for i, (lv, cv, cp) in enumerate(zip(luma_vals, chroma_vals, conf_p50_pct)):
        ax.text(i - w, lv + 1.5, f"{lv:.0f}", ha="center", va="bottom", fontsize=8)
        ax.text(i, cv + 1.5, f"{cv:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w, cp + 1.5, f"{cp:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in conditions], fontsize=9)
    ax.set_ylabel("Signal Value / Confidence %")
    ax.set_title("1. Image Domain Signals & Target Confidence (TRT FP16)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 2: Confidence Threshold Sensitivity Curve (TRT FP16)
    ax = axes[0, 1]
    ths = [float(t) for t in CONF_THRESHOLDS]
    for c in conditions:
        sweep = report["conditions"][c]["backends"]["tensorrt_fp16"]["detections"]["threshold_sweep"]
        rates = [sweep[f"{t:.2f}"]["target_frame_rate_pct"] for t in ths]
        ax.plot(
            ths,
            rates,
            marker="o",
            linewidth=2.3,
            color=cond_colors.get(c, "#10b981"),
            label=f"{c.upper()} ({target_label} frame %)",
        )
        for tx, ry in zip(ths, rates):
            ax.text(tx, ry + 2.0, f"{ry:.0f}%", ha="center", fontsize=8)
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel(f"Frames with {target_label} Detected (%)")
    ax.set_ylim(-5, 112)
    ax.set_xticks(ths)
    ax.set_title("2. Confidence Threshold Sensitivity (TRT FP16)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 3: Quantization Fidelity vs PyTorch FP32 across Day vs IR Night
    ax = axes[1, 0]
    cand_backends = [
        b for b in report["conditions"][conditions[0]]["backends"].keys() if b != "pytorch_fp32"
    ]
    bx = np.arange(len(cand_backends))
    bw = 0.35 if len(conditions) == 2 else 0.45
    for idx, c in enumerate(conditions):
        offset = (idx - (len(conditions) - 1) / 2.0) * bw
        f1s = [
            report["conditions"][c]["backends"][b]["parity_all_vs_fp32"]["f1_vs_fp32"] * 100.0
            for b in cand_backends
        ]
        bars = ax.bar(
            bx + offset,
            f1s,
            bw,
            label=f"{c.upper()} F1 vs FP32",
            color=cond_colors.get(c, "#10b981"),
        )
        for bar, val in zip(bars, f1s):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(bx)
    ax.set_xticklabels(cand_backends, fontsize=9)
    ax.set_ylabel("F1 Agreement vs PyTorch FP32 (%)")
    ax.set_ylim(0, 112)
    ax.set_title("3. Quantization Parity (Day vs IR Night)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: ByteTrack Temporal Stability (TRT FP16)
    ax = axes[1, 1]
    spans = [
        report["conditions"][c]["backends"]["tensorrt_fp16"]["tracking"]["mean_track_lifespan_frames"]
        for c in conditions
    ]
    uids = [
        report["conditions"][c]["backends"]["tensorrt_fp16"]["tracking"]["unique_track_ids"]
        for c in conditions
    ]
    ax2 = ax.twinx()
    b1 = ax.bar(x - 0.18, spans, 0.34, label="Mean Track Lifespan (frames)", color="#10b981")
    b2 = ax2.bar(x + 0.18, uids, 0.34, label="Unique Track IDs (lower = less churn)", color="#f97316")
    ax.set_ylim(0, max(max(spans, default=0.0), 1.0) * 1.28)
    ax2.set_ylim(0, max(max(uids, default=0), 1) * 1.35)
    for bar, v in zip(b1, spans):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + max(max(spans, default=0.0), 1.0) * 0.03, f"{v:.1f}f", ha="center", va="bottom", fontsize=8)
    for bar, v in zip(b2, uids):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + max(max(uids, default=0), 1) * 0.03, f"{v}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in conditions], fontsize=9)
    ax.set_ylabel("Mean Track Lifespan (frames)", color="#047857")
    ax2.set_ylabel("Unique Track IDs", color="#c2410c")
    ax.set_title("4. ByteTrack Temporal Stability (TRT FP16)")
    ax.grid(axis="y", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def render_markdown(report: dict[str, Any], out_md: Path) -> None:
    target = report["target_label"]
    lines = [
        "# Benchmark B5 Results: Daylight vs IR Night Vision Evaluation",
        "",
        f"- **Date:** `{report['timestamp']}`",
        f"- **GPU:** `{report['gpu']}`",
        f"- **Target Class:** `{target}` | **Eval Conf:** `{report['eval_conf']}`",
        "",
        "## 1. Image Domain Diagnostics",
        "",
        "| Condition | Clip | Frames | Resolution | Mean Luma | RGB Chroma Spread | IR Mode (`< 8.0`) | Sharpness (Laplacian) |",
        "|---|---|---:|---|---:|---:|:---:|---:|",
    ]
    for cname, cdata in report["conditions"].items():
        d = cdata["domain"]
        ir_str = "Yes (Monochrome IR)" if d["is_monochrome_ir"] else "No (Color)"
        lines.append(
            f"| `{cname}` | `{cdata['clip']}` | {cdata['frames_evaluated']} | `{cdata['resolution']}` | "
            f"{d['mean_luma']:.1f} | **{d['rgb_chroma_spread']:.2f}** | {ir_str} | {d['laplacian_sharpness']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Detection Confidence, Quantization Parity & Tracking Stability",
            "",
            f"| Condition | Backend | `{target}` Presence % | `{target}` Conf P50 (P10) | Dets/Frame | F1 vs FP32 (All) | Mean IoU | Unique Tracks | Mean Span (frames) | Infer P50 (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cname, cdata in report["conditions"].items():
        for bname, bdata in cdata["backends"].items():
            ds = bdata["detections"]
            ts = bdata["tracking"]
            pa = bdata["parity_all_vs_fp32"]
            lines.append(
                f"| `{cname}` | `{bname}` | {ds['target_frame_presence_pct']:.1f}% | "
                f"**{ds['target_conf']['p50']:.3f}** ({ds['target_conf']['p10']:.3f}) | "
                f"{ds['dets_per_frame']:.2f} | **{pa['f1_vs_fp32']*100:.1f}%** | {pa['mean_iou']:.3f} | "
                f"{ts['unique_track_ids']} | {ts['mean_track_lifespan_frames']:.1f} | "
                f"{bdata['latency_ms']['p50']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Confidence Threshold Sensitivity (`tensorrt_fp16`)",
            "",
            "| Condition | Conf ≥ 0.25 | Conf ≥ 0.35 | Conf ≥ 0.50 | Conf ≥ 0.65 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cname, cdata in report["conditions"].items():
        sw = cdata["backends"]["tensorrt_fp16"]["detections"]["threshold_sweep"]
        cols = [
            f"{sw[f'{t:.2f}']['target_frame_rate_pct']:.1f}% ({sw[f'{t:.2f}']['target_dets_per_frame']:.2f}/f)"
            for t in CONF_THRESHOLDS
        ]
        lines.append(f"| `{cname}` | " + " | ".join(cols) + " |")

    lines.extend(["", "![Benchmark B5 Chart](b5_day_vs_ir_chart.png)", ""])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def _find_latest_clip(samples_dir: Path, prefix: str) -> Path | None:
    matches = sorted(samples_dir.glob(f"{prefix}*2304x1296*.mp4")) or sorted(
        samples_dir.glob(f"{prefix}*.mp4")
    )
    return matches[-1] if matches else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark B5: Daylight vs IR Night Vision Evaluation.")
    p.add_argument("--day-clip", default=None, help="Path to daylight sample clip (auto-detects latest day_*)")
    p.add_argument("--night-clip", default=None, help="Path to IR night sample clip (auto-detects latest night_ir_*)")
    p.add_argument("--samples-dir", default=str(REPO_ROOT / "data" / "samples"))
    p.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    p.add_argument("--stem", default="yolo11s")
    p.add_argument(
        "--decode-backend",
        choices=["pyav_nvdec", "ffmpeg_nvdec", "pyav_cpu", "opencv_cpu"],
        default="pyav_nvdec",
    )
    p.add_argument("--max-frames", type=int, default=450, help="Max frames per clip (450 = 30s @ 15fps)")
    p.add_argument("--conf", type=float, default=0.25, help="Primary evaluation confidence threshold")
    p.add_argument("--target", default="person", help="Primary target class for presence & ByteTrack stability")
    p.add_argument("--no-int8", action="store_true", help="Skip TensorRT INT8 backend")
    p.add_argument(
        "--allow-single",
        action="store_true",
        help="Allow running with only one condition (e.g., daylight dry-run before recording night_ir)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    samples_dir = Path(args.samples_dir)
    mdir = Path(args.models_dir)

    day_clip = Path(args.day_clip) if args.day_clip else _find_latest_clip(samples_dir, "day")
    night_clip = Path(args.night_clip) if args.night_clip else _find_latest_clip(samples_dir, "night_ir")

    if day_clip is None or not day_clip.exists():
        console.print(
            "[red]Missing daylight clip.[/red] Capture one first:\n"
            "  python scripts/probe_camera.py --record-seconds 30 --tag day"
        )
        return 1

    if (night_clip is None or not night_clip.exists()) and not args.allow_single:
        console.print(
            "[yellow]No IR night clip found in data/samples/ yet.[/yellow]\n"
            "Turn off the room lights so EZVIZ switches to IR Night Vision, then record:\n"
            "  [bold]python scripts/probe_camera.py --record-seconds 30 --tag night_ir[/bold]\n"
            "Then re-run:\n"
            "  [bold]python benchmarks/bench_b5_day_vs_ir.py[/bold]\n"
            "(Or pass --allow-single to run a daylight-only smoke check.)"
        )
        return 2

    backends_spec: list[tuple[str, Path]] = [
        ("pytorch_fp32", mdir / f"{args.stem}.pt"),
        ("tensorrt_fp16", mdir / f"{args.stem}_fp16.engine"),
    ]
    int8_path = mdir / f"{args.stem}_int8.engine"
    if not args.no_int8 and int8_path.exists():
        backends_spec.append(("tensorrt_int8", int8_path))

    for bname, bpath in backends_spec:
        if not bpath.exists():
            console.print(f"[red]Missing model artifact for {bname}: {bpath}[/red]")
            return 1

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    console.print(f"[bold cyan]Benchmark B5: Daylight vs IR Night Vision[/bold cyan] | GPU: {gpu_name}")

    conditions_out: dict[str, Any] = {}
    conditions_out["daylight"] = evaluate_condition(
        "daylight",
        day_clip,
        backends_spec,
        decode_backend=args.decode_backend,
        max_frames=args.max_frames,
        eval_conf=args.conf,
        target_label=args.target,
    )
    if night_clip is not None and night_clip.exists():
        conditions_out["night_ir"] = evaluate_condition(
            "night_ir",
            night_clip,
            backends_spec,
            decode_backend=args.decode_backend,
            max_frames=args.max_frames,
            eval_conf=args.conf,
            target_label=args.target,
        )

    report = {
        "benchmark": "B5_day_vs_ir",
        "timestamp": datetime.now().isoformat(),
        "gpu": gpu_name,
        "target_label": args.target,
        "eval_conf": args.conf,
        "conditions": conditions_out,
    }

    res_dir = REPO_ROOT / "benchmarks" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_json = res_dir / "b5_day_vs_ir_results.json"
    out_md = res_dir / "b5_day_vs_ir_summary.md"
    out_png = res_dir / "b5_day_vs_ir_chart.png"

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_markdown(report, out_md)
    render_charts(report, out_png)

    table = Table(title="Benchmark B5 Summary (tensorrt_fp16)")
    table.add_column("Condition")
    table.add_column("IR Mode?")
    table.add_column("Chroma Spread", justify="right")
    table.add_column(f"{args.target} Presence %", justify="right")
    table.add_column("Conf P50", justify="right")
    table.add_column("F1 vs FP32", justify="right")
    table.add_column("Tracks / Span", justify="right")
    for cname, cdata in conditions_out.items():
        d = cdata["domain"]
        trt = cdata["backends"]["tensorrt_fp16"]
        table.add_row(
            cname,
            "YES" if d["is_monochrome_ir"] else "NO",
            f"{d['rgb_chroma_spread']:.2f}",
            f"{trt['detections']['target_frame_presence_pct']:.1f}%",
            f"{trt['detections']['target_conf']['p50']:.3f}",
            f"{trt['parity_all_vs_fp32']['f1_vs_fp32']*100:.1f}%",
            f"{trt['tracking']['unique_track_ids']} / {trt['tracking']['mean_track_lifespan_frames']:.1f}f",
        )
    console.print(table)
    console.print(f"[green]Saved:[/green] {out_json.name}, {out_md.name}, {out_png.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

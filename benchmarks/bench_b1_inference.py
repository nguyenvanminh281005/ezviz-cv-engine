#!/usr/bin/env python3
"""Benchmark B1: Inference Runtime & Quantization Benchmark on RTX 5060 Ti (16GB).

Compares 5 backends on YOLO11s (640x640) across batch sizes [1, 4, 8, 16]:
  - pytorch_fp32
  - pytorch_fp16
  - onnxruntime_cuda
  - tensorrt_fp16
  - tensorrt_int8 (calibrated on real EZVIZ CS-TY1 frames)

Also evaluates detection agreement (IoU & F1 vs PyTorch FP32 baseline) on real
EZVIZ CS-TY1 frames so speedups are paired with concrete fidelity metrics.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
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

from ezviz_cv.inference import Detection, create_detector  # noqa: E402
from ezviz_cv.ingest import create_decoder  # noqa: E402
from ezviz_cv.telemetry import HardwareSampler, latency_stats  # noqa: E402

console = Console()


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
) -> dict[str, float]:
    """Measure precision, recall, F1, and mean IoU relative to FP32 reference."""
    tp = 0
    fp = 0
    fn = 0
    matched_ious: list[float] = []

    for r_list, c_list in zip(ref_preds, cand_preds):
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

    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision_vs_fp32": round(prec, 4),
        "recall_vs_fp32": round(rec, 4),
        "f1_vs_fp32": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "ref_total_dets": sum(len(x) for x in ref_preds),
        "cand_total_dets": sum(len(x) for x in cand_preds),
    }


def load_eval_frames(samples_dir: Path, max_frames: int = 60) -> list[np.ndarray]:
    clips = sorted(samples_dir.glob("*2304x1296*.mp4")) or sorted(samples_dir.glob("*.mp4"))
    if not clips:
        return []
    all_frames: list[np.ndarray] = []
    with create_decoder("pyav_nvdec", str(clips[-1])) as dec:
        for pkt in dec.frames():
            all_frames.append(pkt.frame)
    indices = np.linspace(0, len(all_frames) - 1, min(max_frames, len(all_frames)), dtype=int)
    return [all_frames[int(i)] for i in indices]


def bench_backend(
    backend: str,
    model_path: Path,
    batch_sizes: list[int],
    eval_frames: list[np.ndarray],
    imgsz: int = 640,
    warmup_iters: int = 60,
    bench_iters: int = 200,
) -> tuple[dict[str, Any], list[list[Detection]]]:
    torch.cuda.empty_cache()
    gc.collect()

    det = create_detector(backend, model_path, imgsz=imgsz)
    batch_results: dict[str, Any] = {}

    for bs in batch_sizes:
        iters = bench_iters if bs <= 4 else max(80, bench_iters // 2)
        det.warmup(batch_size=bs, iters=warmup_iters)

        # Pre-allocate input on appropriate device/host to measure realistic runtime call
        rng = np.random.default_rng(123)
        dummy_np = rng.random((bs, 3, imgsz, imgsz), dtype=np.float32)
        # For PyTorch & TensorRT we also measure device-resident tensor inference (pure GPU)
        use_gpu_input = backend in ("pytorch_fp32", "pytorch_fp16", "tensorrt_fp16", "tensorrt_int8")
        gpu_tensor = torch.from_numpy(dummy_np).cuda() if use_gpu_input else None

        latencies_ms: list[float] = []
        sampler = HardwareSampler(interval_sec=0.05)
        sampler.start()
        t_wall0 = time.perf_counter()

        for _ in range(iters):
            t0 = time.perf_counter()
            det.infer_raw(gpu_tensor if gpu_tensor is not None else dummy_np)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        wall_sec = time.perf_counter() - t_wall0
        hw = sampler.stop()
        lstats = latency_stats(latencies_ms)
        throughput_fps = (iters * bs) / max(wall_sec, 1e-6)

        batch_results[str(bs)] = {
            "batch_size": bs,
            "iters": iters,
            "throughput_fps": round(throughput_fps, 2),
            "latency_ms": lstats,
            "per_image_ms": round(lstats["p50"] / bs, 3),
            "hardware": hw.to_dict(),
        }
        console.print(
            f"  {backend:18s} | bs={bs:2d} | {throughput_fps:8.1f} FPS | "
            f"P50={lstats['p50']:5.2f}ms P95={lstats['p95']:5.2f}ms P99={lstats['p99']:5.2f}ms | "
            f"GPU={hw.gpu_util_mean_pct:4.0f}% VRAM={hw.vram_used_max_mb:5.0f}MB"
        )

    # Evaluate predictions on real EZVIZ frames for parity check
    eval_preds: list[list[Detection]] = []
    for frame in eval_frames:
        out = det.predict([frame])
        eval_preds.append(out.detections[0] if out.detections else [])

    del det
    torch.cuda.empty_cache()
    gc.collect()

    return {"backend": backend, "model_file": model_path.name, "batches": batch_results}, eval_preds


def render_charts(report: dict[str, Any], out_png: Path) -> None:
    backends = list(report["backends"].keys())
    batch_sizes = report["batch_sizes"]

    colors = {
        "pytorch_fp32": "#64748b",
        "pytorch_fp16": "#3b82f6",
        "onnxruntime_cuda": "#8b5cf6",
        "tensorrt_fp16": "#10b981",
        "tensorrt_int8": "#f59e0b",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=150)
    fig.suptitle(
        f"Benchmark B1: YOLO11s (640x640) Runtime & Quantization on {report['system']['gpu']}\n"
        f"PyTorch {report['system']['torch']} | TensorRT {report['system']['tensorrt']} | ORT {report['system']['ort']}",
        fontsize=11.5,
        fontweight="bold",
    )

    # 1. Batch=1 Latency (P50 / P95 / P99)
    ax = axes[0, 0]
    x = np.arange(len(backends))
    w = 0.25
    p50s = [report["backends"][b]["batches"]["1"]["latency_ms"]["p50"] for b in backends]
    p95s = [report["backends"][b]["batches"]["1"]["latency_ms"]["p95"] for b in backends]
    p99s = [report["backends"][b]["batches"]["1"]["latency_ms"]["p99"] for b in backends]
    ax.bar(x - w, p50s, w, label="P50", color="#10b981")
    ax.bar(x, p95s, w, label="P95", color="#3b82f6")
    ax.bar(x + w, p99s, w, label="P99", color="#ef4444")
    for i, v in enumerate(p50s):
        ax.text(i - w, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for i, v in enumerate(p95s):
        ax.text(i, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("1. Batch=1 Inference Latency (ms, lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(backends, rotation=15, fontsize=8.5)
    ax.set_ylabel("Latency (ms)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Throughput scaling across Batch Sizes 1..16
    ax = axes[0, 1]
    for b in backends:
        fps_vals = [report["backends"][b]["batches"][str(bs)]["throughput_fps"] for bs in batch_sizes]
        ax.plot(batch_sizes, fps_vals, marker="o", linewidth=2.2, label=b, color=colors.get(b))
        ax.text(batch_sizes[-1] + 0.25, fps_vals[-1], f"{fps_vals[-1]:.0f}", va="center", fontsize=8)
    ax.set_title("2. Aggregate Throughput Scaling (FPS, higher is better)")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Images / sec (FPS)")
    ax.set_xticks(batch_sizes)
    ax.set_xlim(0.5, max(batch_sizes) + 2.2)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Speedup vs PyTorch FP32 (Batch=1 & Batch=16)
    ax = axes[1, 0]
    ref_b1 = report["backends"]["pytorch_fp32"]["batches"]["1"]["throughput_fps"]
    ref_b16 = report["backends"]["pytorch_fp32"]["batches"][str(batch_sizes[-1])]["throughput_fps"]
    sp_b1 = [report["backends"][b]["batches"]["1"]["throughput_fps"] / ref_b1 for b in backends]
    sp_b16 = [
        report["backends"][b]["batches"][str(batch_sizes[-1])]["throughput_fps"] / ref_b16
        for b in backends
    ]
    ax.bar(x - 0.18, sp_b1, 0.35, label="Batch=1 Speedup", color="#3b82f6")
    ax.bar(x + 0.18, sp_b16, 0.35, label=f"Batch={batch_sizes[-1]} Speedup", color="#10b981")
    for i, (v1, v16) in enumerate(zip(sp_b1, sp_b16)):
        ax.text(i - 0.18, v1 + 0.05, f"{v1:.2f}x", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + 0.18, v16 + 0.05, f"{v16:.2f}x", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(1.0, linestyle="--", color="#64748b", alpha=0.6)
    ax.set_title("3. Speedup Relative to PyTorch FP32")
    ax.set_xticks(x)
    ax.set_xticklabels(backends, rotation=15, fontsize=8.5)
    ax.set_ylabel("Speedup (x)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 4. Pareto: Batch=1 Latency vs Agreement F1 on Real EZVIZ Frames
    ax = axes[1, 1]
    for b in backends:
        lat = report["backends"][b]["batches"]["1"]["latency_ms"]["p50"]
        agr = report["agreement_vs_fp32"].get(b, {})
        f1 = agr.get("f1_vs_fp32", 1.0)
        iou = agr.get("mean_iou", 1.0)
        ax.scatter(lat, f1 * 100.0, s=140, color=colors.get(b), label=f"{b} (IoU={iou:.3f})", zorder=4)
        ax.annotate(
            b,
            (lat, f1 * 100.0),
            textcoords="offset points",
            xytext=(6, -12 if b == "tensorrt_fp16" else 6),
            fontsize=8,
        )
    ax.set_title("4. Speed vs Fidelity Pareto (Real EZVIZ CS-TY1 Frames)")
    ax.set_xlabel("Batch=1 P50 Latency (ms, lower is better)")
    ax.set_ylabel("F1 Agreement vs PyTorch FP32 (%)")
    ax.set_ylim(max(50.0, min(90.0, min(v.get("f1_vs_fp32", 1.0) * 100 for v in report["agreement_vs_fp32"].values()) - 5)), 102.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def render_markdown(report: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Benchmark B1 Results: YOLO11s Runtime & Quantization (RTX 5060 Ti 16GB)",
        "",
        f"- **Date:** `{report['timestamp']}`",
        f"- **GPU:** `{report['system']['gpu']}`",
        f"- **PyTorch:** `{report['system']['torch']}` | **TensorRT:** `{report['system']['tensorrt']}` | **ORT:** `{report['system']['ort']}`",
        "",
        "## 1. Batch=1 Latency & Real-Frame Parity (640x640)",
        "",
        "| Backend | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (FPS) | Speedup vs FP32 | Peak VRAM (MB) | F1 vs FP32 | Mean IoU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ref_fps = report["backends"]["pytorch_fp32"]["batches"]["1"]["throughput_fps"]
    for b, data in report["backends"].items():
        b1 = data["batches"]["1"]
        ls = b1["latency_ms"]
        hw = b1["hardware"]
        agr = report["agreement_vs_fp32"].get(b, {})
        sp = b1["throughput_fps"] / ref_fps
        lines.append(
            f"| `{b}` | **{ls['p50']:.2f}** | {ls['p95']:.2f} | {ls['p99']:.2f} | "
            f"**{b1['throughput_fps']:.1f}** | {sp:.2f}x | {hw['vram_used_max_mb']:.0f} | "
            f"{agr.get('f1_vs_fp32', 1.0)*100:.1f}% | {agr.get('mean_iou', 1.0):.3f} |"
        )

    lines.extend(["", "## 2. Multi-Batch Throughput Scaling (FPS)", ""])
    bs_header = " | ".join(f"Batch {bs}" for bs in report["batch_sizes"])
    lines.append(f"| Backend | {bs_header} |")
    lines.append("|---|" + "---:|" * len(report["batch_sizes"]))
    for b, data in report["backends"].items():
        vals = " | ".join(
            f"**{data['batches'][str(bs)]['throughput_fps']:.1f}**" for bs in report["batch_sizes"]
        )
        lines.append(f"| `{b}` | {vals} |")

    lines.extend(["", "![Benchmark B1 Chart](b1_inference_chart.png)", ""])
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark B1: YOLO11s Runtime & Quantization.")
    parser.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--stem", default="yolo11s")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    mdir = Path(args.models_dir)
    specs = [
        ("pytorch_fp32", mdir / f"{args.stem}.pt"),
        ("pytorch_fp16", mdir / f"{args.stem}.pt"),
        ("onnxruntime_cuda", mdir / f"{args.stem}_dynamic.onnx"),
        ("tensorrt_fp16", mdir / f"{args.stem}_fp16.engine"),
        ("tensorrt_int8", mdir / f"{args.stem}_int8.engine"),
    ]
    for name, path in specs:
        if not path.exists():
            console.print(f"[red]Missing model artifact for {name}:[/red] {path}")
            return 1

    import onnxruntime as ort
    import tensorrt as trt

    sys_info = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": f"{torch.__version__} (cu{torch.version.cuda})",
        "tensorrt": trt.__version__,
        "ort": ort.__version__,
        "os": platform.platform(),
    }
    console.print(f"[bold cyan]Benchmark B1[/bold cyan] | {sys_info['gpu']} | TensorRT {sys_info['tensorrt']}")

    eval_frames = load_eval_frames(REPO_ROOT / "data" / "samples", max_frames=60)
    console.print(f"Loaded {len(eval_frames)} real EZVIZ CS-TY1 frames for quantization parity eval.\n")

    results_map: dict[str, Any] = {}
    preds_map: dict[str, list[list[Detection]]] = {}

    for backend, path in specs:
        console.print(f"[bold]>>> {backend}[/bold] ({path.name})")
        res, preds = bench_backend(
            backend=backend,
            model_path=path,
            batch_sizes=args.batch_sizes,
            eval_frames=eval_frames,
            bench_iters=args.iters,
        )
        results_map[backend] = res
        preds_map[backend] = preds

    ref_preds = preds_map["pytorch_fp32"]
    agreement: dict[str, dict[str, float]] = {}
    for b, preds in preds_map.items():
        agreement[b] = compute_agreement_vs_ref(ref_preds, preds)

    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now().isoformat(),
        "system": sys_info,
        "batch_sizes": args.batch_sizes,
        "backends": results_map,
        "agreement_vs_fp32": agreement,
    }
    (out_dir / "b1_inference_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_markdown(report, out_dir / "b1_inference_summary.md")
    render_charts(report, out_dir / "b1_inference_chart.png")
    console.print("\n[bold green]Saved Benchmark B1 JSON, Markdown & Chart PNG![/bold green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

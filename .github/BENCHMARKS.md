# Benchmark & Evaluation Plan: `ezviz-cv-engine`

All benchmarks must be **reproducible via CLI**, pinned to explicit software/driver versions, and run after GPU warmup (`>= 100` iterations) with NVML hardware telemetry (`GPU util`, `NVDEC util`, `VRAM`, `Power W`, `Temp °C`, `CPU %`).

---

## 1. Benchmark Suite Overview

### B1. Inference Runtime & Quantization Benchmark (RTX 5060 Ti 16GB)
Compare execution backends on identical input tensors (`640×640`, batch sizes `1, 4, 8, 16`) for primary detector (e.g., `YOLO11s` / `YOLO11m` / `RT-DETR-L`):

| Runtime / Precision | Batch | Latency P50 (ms) | Latency P95 (ms) | Latency P99 (ms) | Throughput (FPS) | Peak VRAM (MB) | mAP@50-95 (COCO / Custom) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 1 | TBD | TBD | TBD | TBD | TBD | TBD |
| PyTorch FP16 | 1 | TBD | TBD | TBD | TBD | TBD | TBD |
| ONNX Runtime (CUDA EP) | 1 | TBD | TBD | TBD | TBD | TBD | TBD |
| TensorRT FP16 | 1 | TBD | TBD | TBD | TBD | TBD | TBD |
| TensorRT INT8 (PTQ) | 1 | TBD | TBD | TBD | TBD | TBD | TBD |

*Deliverable:* Latency CDF plots + Accuracy-vs-Latency Pareto frontier.

---

### B2. Video Decode & Ingest Benchmark (CPU vs NVDEC)
Compare ingest pipelines on recorded EZVIZ CS-TY1 streams (**Sub 640×360** vs **Main 2304×1296 H.264/H.265**):
- `OpenCV VideoCapture (CPU FFmpeg)`
- `PyAV / FFmpeg CPU`
- `PyAV / FFmpeg / GStreamer NVDEC (GPU)`

**Metrics:** Decode latency/frame (ms), CPU utilization (%), NVDEC engine utilization (%), Frame drop rate (%), Latency drift over 30 minutes of continuous streaming.

---

### B3. End-to-End Stage Latency Breakdown
Instrument every frame with monotonic timestamps (`t0..t5`):
1. `t0 -> t1`: RTSP packet arrival & decode
2. `t1 -> t2`: Preprocess / GPU upload
3. `t2 -> t3`: Primary detection inference
4. `t3 -> t4`: Tracking + conditional Re-ID/Face + analytics
5. `t4 -> t5`: Overlay encoding / alert dispatch

**Goal:** Identify exact bottleneck share (%) per stage at P50, P95, and P99.

---

### B4. Multi-Stream Stress & Saturation Test
Use **MediaMTX** locally to serve recorded EZVIZ CS-TY1 loops as `1, 2, 4, 8, 12, 16` simultaneous RTSP streams.
- Measure: Aggregate FPS, Per-stream effective FPS, Dropped frames (%), GPU compute util, NVDEC util, VRAM consumption, and end-to-end P95 latency.
- Determine the exact **saturation point** (max real-time streams at target FPS on RTX 5060 Ti 16GB) for both `640×360` and `2304×1296`.

---

### B5. Real-World Accuracy Eval (Daylight vs IR Night Vision)
Curate a private evaluation set of **50–100 short clips** captured directly from the EZVIZ CS-TY1 in realistic home conditions:
- **Condition 1:** Bright daylight / indoor artificial light
- **Condition 2:** Low light transition
- **Condition 3:** Monochrome **IR Night Vision** (high noise, glowing eyes, IR glare)
- **Condition 4:** Challenging angles / partial occlusion / fast motion

**Metrics:**
- Detection Precision / Recall / F1 (Day vs IR Night drop-off analysis).
- Tracking stability: **ID Switches (IDSW)** and **MOTA / IDF1** on annotated sequences.
- Face / Re-ID: True Accept Rate (TAR) @ False Accept Rate (FAR `<= 1%`) across Day vs IR Night.
- False Alarm Rate (alerts/hour): EZVIZ built-in motion detection vs `ezviz-cv-engine` spatial rules.

---

### B6. Active PTZ Tracking Control Benchmark *(if PTZ is enabled)*
- **Command-to-motion latency:** Time from sending Pan/Tilt command to observed optical-flow shift in video stream (ms) — comparing local ONVIF/ISAPI vs Cloud API.
- **Centering error (px / % frame):** Mean absolute error between target center and frame center during walking trajectories.
- **Oscillation / Overshoot count:** Stability before vs after dead-zone and PID damping tuning.

---

## 2. Reproducibility Standards
- Save raw per-frame latency logs (`.parquet` or `.jsonl`) alongside machine metadata (`nvidia-smi`, CUDA/TensorRT/PyTorch versions, git commit SHA).
- Generate reproducible charts (`matplotlib`) committed into `benchmarks/results/` for the portfolio README.

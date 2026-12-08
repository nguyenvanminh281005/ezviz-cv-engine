# ezviz-cv-engine

High-throughput, low-latency **Real-Time Computer Vision, Multi-Stream NVDEC, TensorRT 11, and Active ONVIF PTZ Engine** built and benchmarked on real consumer IP camera hardware (**EZVIZ CS-TY1 3MP HEVC**) running on an **NVIDIA RTX 5060 Ti (16 GB, Blackwell)**.

> Designed both for **24/7 local home deployment** (zero cloud dependency, live MJPEG preview, Prometheus `/metrics`, pre/post-event MP4 ring buffer, Telegram/Webhook alerting, and local ONVIF auto-tracking) and as a **CV Systems / Inference Engineering benchmark suite**.

---

## Hardware & Software Environment

| Component | Verified Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5060 Ti — 16 GB VRAM (Blackwell `sm_120`, Driver `595.99.02`) |
| **CPU / RAM** | AMD Ryzen 9 9900X (12C/24T) / 32 GB RAM (Linux) |
| **Camera** | EZVIZ `CS-TY1-R105-1L3WF` (`V5.3.8`) — Main `2304×1296@15fps HEVC`, Sub `768×432@10fps HEVC`, Local ONVIF PTZ |
| **Stack** | Python 3.11, PyTorch `2.11.0+cu128`, TensorRT `11.5.0.63` (Strongly-Typed FP16 & Q/DQ INT8), ONNX Runtime GPU `1.23.2`, PyAV/FFmpeg NVDEC (`hevc_cuvid`), MediaMTX |

---

## System Architecture

```text
EZVIZ CS-TY1 3MP (LAN RTSP 554 + Local ONVIF 80)
   │
   ▼
[LatestFrameRTSPReader]  ── GPU NVDEC (`hevc_cuvid` + CUVID resize) + size-1 drop-oldest slot
   │                        (eliminates unbounded buffer lag; auto-reconnect watchdog)
   ▼
[TensorRT 11 Engine]     ── Strongly-Typed FP16 / Q/DQ INT8 (dynamic micro-batching 1..16)
   │
   ▼
[ByteTrack + Spatial]    ── Multi-object tracking + ROI intrusion, loitering dwell, tripwire count
   │
   ├──▶ [Active ONVIF PTZ]     ── Async worker + dead-zone pulse-damped PD + auto-return Home preset
   ├──▶ [YOLO11-Pose Cascade]  ── Conditional TRT FP16 (`1.06 ms`) Fall Detection & Hands-Free Gestures
   ├──▶ [Event Ring Buffer]    ── 3s pre + 5s post MP4 clip + JPEG + JSON EventPayload (Tier-1 contract)
   └──▶ [HTTP Control & Metrics] ── Live MJPEG `/stream` + `/metrics` + `/ptz/*`, `/zones`, `/occupancy`
```

Detailed engineering docs live in [`.github/`](.github/):
- [Project Specification](.github/PROJECT.md) · [System Architecture](.github/ARCHITECTURE.md) · [Benchmark Plan](.github/BENCHMARKS.md) · [Roadmap](.github/ROADMAP.md)

---

## Two-Tier Stack & Integration Boundary

This repository implements **Tier 1 (Real-Time Perception, Multi-Stream CV & Active PTZ Control)** as a standalone, headless engine focused on millisecond-level latency, GPU/NVDEC efficiency, and physical camera control.

It is intentionally decoupled from VLM reasoning and web UI, exposing two clean integration boundaries:
- **Event Contract:** emits structured `EventPayload` JSON + keyframe JPEG + pre/post MP4 evidence clips (folder / JSONL / Webhook / Telegram).
- **Live HTTP Control & Telemetry (`:9108`):**
  - **Monitoring:** `GET /stream` (MJPEG), `GET /snapshot`, `GET /metrics` (Prometheus), `GET /health`
  - **PTZ Control:** `GET /ptz/status`, `POST /ptz/move`, `POST /ptz/stop`, `POST /ptz/home`, `POST /ptz/set-home`, `POST /ptz/auto-track` (with automatic return to `sentinel_home` preset after idle)
  - **Spatial & Occupancy:** `GET`/`PUT /zones` (hot-reload doorway tripwire persisted to `configs/zones.json`), `GET`/`POST /occupancy` (Home-gated room occupancy counter persisted to `data/occupancy.json`)

> **Companion Repo (Tier 2 & 3):** For downstream Local VLM semantic reasoning, policy triage, HITL Telegram alerts, face recognition, event memory Q&A, and the Next.js Web Dashboard, see **[`ezviz-vlm-sentinel`](https://github.com/nguyenvanminh281005/ezviz-vlm-sentinel)**.

---

## Benchmark Highlights (All Measured on Real Hardware)

### B1. Inference Runtime & Quantization Pareto (`YOLO11s`, `640×640`)
Full report: [b1_inference_summary.md](benchmarks/results/b1_inference_summary.md)

| Backend | Batch=1 P50 (ms) | Batch=1 FPS | Batch=4 FPS | Batch=16 FPS | Speedup (bs=1 / bs=16) | F1 vs FP32 | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | 2.70 | 359.4 | 360.1 | 304.0 | 1.00× / 1.00× | 100.0% | 1.000 |
| `pytorch_fp16` | 1.84 | 515.3 | 637.5 | 574.7 | 1.43× / 1.89× | 99.4% | 0.994 |
| `onnxruntime_cuda` | 3.75 | 259.6 | 298.2 | 259.4 | 0.72× / 0.85× | 100.0% | 1.000 |
| **`tensorrt_fp16`** | **0.99** | **980.5** | **1,424.3** | **1,138.5** | **2.73× / 3.75×** | **99.4%** | **0.994** |
| **`tensorrt_int8` (Mixed FP16+INT8)** | **0.92** | **1,069.9** | **1,651.8** | **1,356.6** | **2.98× / 4.46×** | **88.1%*** | **0.983** |

*\*Quantization ablation takeaway: Naive all-Conv MinMax INT8 PTQ dropped F1 to **`47.3%`** (`IoU 0.927`). Switching to **sensitivity-guided Mixed-Precision FP16+INT8** (keeping stem `/model.0–1`, C2PSA `/model.10`, FPN outputs `/model.13,16,19,22`, and Detect head `/model.23` in FP16 Tensor Cores while running backbone Convs in Percentile-calibrated INT8 across Day+IR clips) boosted F1 by **+40.8 pts (`47.3% → 88.1%`, `IoU 0.983`, `100%` on `person`)** while staying faster than FP16 (**`0.92 ms` bs=1, `1,652 FPS` bs=4**).*

![Benchmark B1 Chart](benchmarks/results/b1_inference_chart.png)

---

### B2. Video Decode (CPU vs GPU NVDEC) & Live RTSP Anti-Drift
Full report: [b2_decode_summary.md](benchmarks/results/b2_decode_summary.md)

* **Decode + Downscale (`2304×1296 HEVC` → `640×360`):**
  * `pyav_cpu`: `1,190 FPS`, **P99 = `19.43 ms`** (HEVC keyframe spike), **`816.6%` CPU** (~8.2 cores)
  * `pyav_nvdec` (CUVID resize): **`1,044 FPS`**, **P99 = `1.29 ms` (15× lower tail latency)**, `125.9%` CPU
  * `ffmpeg_nvdec` (CUVID resize): **`921 FPS`**, **P99 = `1.60 ms`**, **`15.3%` CPU (53× lower CPU)**
* **Live EZVIZ RTSP Anti-Drift (18s @ `140 ms` slow consumer on `15 FPS` stream):**
  * Naive `cv2.VideoCapture`: drifted linearly to **`9,519 ms` (~9.5s lag)**
  * `LatestFrameRTSPReader` (size-1 drop-oldest): stayed bounded at **`8 ms` final lag** (`P95 = 87 ms`, dropped 143 stale frames)

![Benchmark B2 Chart](benchmarks/results/b2_decode_chart.png)

---

### B3. End-to-End Stage Latency Breakdown (`2304×1296 HEVC`)
Full report: [b3_pipeline_summary.md](benchmarks/results/b3_pipeline_summary.md)

| Pipeline Configuration | E2E FPS | Decode | Preprocess | Infer | NMS | Track+Rules | Render | **Total P50** | **Total P95** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline: `OpenCV + PyTorch FP32 (2K)` | 128.3 | 0.95 | 1.61 | 3.18 | 0.55 | 0.06 | 0.37 | 6.88 ms | 7.83 ms |
| Optimized: `NVDEC + TRT FP16 (2K)` | 178.3 | 1.33 | 0.96 | 1.47 | 0.61 | 0.06 | 0.35 | 4.78 ms | 5.12 ms |
| **Optimized: `NVDEC + TRT FP16 (640p)`** | **294.1** | 0.33 | 0.46 | 1.41 | 0.42 | 0.04 | 0.07 | **2.73 ms** | **3.03 ms** |
| Max Speed: `NVDEC + TRT INT8 (640p)` | 329.2 | 0.33 | 0.47 | 1.31 | 0.39 | 0.01 | 0.05 | 2.54 ms | 2.87 ms |

![Benchmark B3 Chart](benchmarks/results/b3_pipeline_chart.png)

---

### B4. Multi-Stream RTSP Scaling (`1 → 16` × `2304×1296@15fps HEVC` via MediaMTX)
Full report: [b4_multistream_summary.md](benchmarks/results/b4_multistream_summary.md)

* Sustains **`< 35 ms` P95 SLO** up to **8 concurrent 2K HEVC RTSP streams** (`105.9 FPS`, `P95 = 32.53 ms`, `43.7%` CPU, `13.7%` GPU, `6.1%` NVDEC, `3.2 GB` VRAM).
* Scales cleanly to **16 concurrent 2K HEVC streams** (`197.2 FPS`, `31.8%` GPU, `15.6%` NVDEC, `5.3 GB / 16 GB` VRAM — leaving **>10 GB VRAM headroom** for a co-resident Local VLM in `ezviz-vlm-sentinel`).
* At **16 streams**, `ffmpeg_nvdec` uses **3.9× less CPU** than `pyav_cpu` (`78.2%` vs `303.3%`) with higher FPS (`197.2` vs `182.0`) and lower drop rate (`17.6%` vs `24.2%`).

![Benchmark B4 Chart](benchmarks/results/b4_multistream_chart.png)

---

### B5. Daylight vs IR Night Vision Evaluation (Controlled Walking Clips, `2304×1296 HEVC`)
Full report: [b5_day_vs_ir_summary.md](benchmarks/results/b5_day_vs_ir_summary.md)

| Condition | Chroma Spread | Sharpness | Backend | `person` Presence | `person` Conf P50 | F1 vs FP32 (All) | Mean IoU | ByteTrack IDs / Mean Span |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `daylight` (Color) | `19.29` | `818.8` | **`tensorrt_fp16`** | **91.0%** | **0.878** | **99.9%** | **0.994** | **`3` IDs / `91.0f`** |
| `daylight` (Color) | `19.29` | `818.8` | **`tensorrt_int8` (Mixed)** | **90.0%** | **0.872** | **87.3%** | **0.977** | `4` IDs / `68.2f` |
| `night_ir` (Mono IR) | **`0.00`** | `322.1` | **`tensorrt_fp16`** | **79.1%** | **0.869** | **99.5%** | **0.994** | **`6` IDs / `40.3f`** |
| `night_ir` (Mono IR) | **`0.00`** | `322.1` | **`tensorrt_int8` (Mixed)** | **78.1%** | **0.868** | **88.7%** | **0.981** | **`4` IDs / `60.0f`** |

*Key findings:*
* **Zero FP16 IR penalty & recovered INT8:** `tensorrt_fp16` holds **99.5% F1 / 0.994 IoU** vs `pytorch_fp32` in pure monochrome IR (`ChromaSpread = 0.00`), while **Mixed-Precision FP16+INT8** recovers IR F1 from `76.9% → 88.7%` (`IoU 0.981`) and Daylight F1 from `71.2% → 87.3%` (`IoU 0.977`).
* **Tracking fragmentation is the real IR bottleneck:** IR optics/motion blur cuts frame sharpness **2.5×** (`818.8 → 322.1`), causing ByteTrack mean track lifespan to drop **2.26×** (`91.0f` / `3` IDs in color → `40.3f` / `6` IDs in IR).

![Benchmark B5 Chart](benchmarks/results/b5_day_vs_ir_chart.png)

---

### Conditional YOLO11s-Pose Cascade (Fall Detection & Hands-Free Gesture Control)

* **Engine:** `YOLO11s-Pose` TensorRT 11 FP16 (`models/yolo11s-pose_fp16.engine`), triggered conditionally only when a `person` track is active: **`1.06 ms` P50** (`1.18 ms` P95, **`922.5 FPS`** bs=1; **`1,384.5 FPS`** bs=4).
* **Real-Clip Validation (Day & IR Night walking clips):** detects COCO-17 skeletons on **95.3%** of Daylight frames (`torso_angle` P50 `5.0°`, P95 `16.1°`) and **81.1%** of IR Night frames (`torso_angle` P50 `4.2°`, P95 `13.9°`) with **`0` false-alarm falls** and **`0` false-alarm gestures**.
* **Fall Detection (`--pose`):** multi-cue temporal state machine (torso angle `≥ 52°`, horizontal aspect ratio, rapid vertical drop boost, sustained confirmation `1.2–2.0s`, cooldown) emitting high-priority `fall_detected` events into the ring buffer, Telegram/Webhook dispatcher, and `ezviz-vlm-sentinel`.
* **Hands-Free Gesture Control (`--pose-gestures`, held ≥ 1.0s):**
  * **Both Hands Up** → toggle PTZ auto-tracking ON/OFF
  * **Right Hand Up** → return PTZ to saved `sentinel_home` preset
  * **Left Hand Up** → capture instant snapshot/clip event (`gesture_snapshot`)

---

### B6. Local ONVIF PTZ Optical-Flow Latency & Closed-Loop Stability
Full report: [b6_ptz_summary.md](benchmarks/results/b6_ptz_summary.md)

* **ONVIF Local `ContinuousMove` RPC:** **`86.2 ms` P50** (`Stop` RPC: **`76.5 ms` P50**).
* **End-to-End Command → Visual Motion (measured via Farneback Optical Flow on live RTSP):**
  * **Before RTSP low-latency tuning** (default FFmpeg probe/buffer): **`2,092.1 ms` P50**
  * **After tuning** (`probesize=32KB`, `analyzeduration=0`, `max_delay=0`, `nobuffer+discardcorrupt`, single-thread decode): **`584.5 ms` P50** (min **`386.9 ms`** — **3.6× reduction in glass-to-glass latency**)
* **Hardware Quirk Discovered & Fixed:** EZVIZ `CS-TY1-R105` (`V5.3.8`) returns `HTTP 200 OK` yet **silently ignores simultaneous diagonal Pan+Tilt (`vx != 0` and `vy != 0`)** ONVIF commands (`0.00 px` optical flow). Enforcing dominant-axis single-axis scheduling (`single_axis_only=True`) resolves this cleanly.
* **Control Stability (`584 ms` measured delay):** Tuned dead-zone pulse-damped PD reduces direction flips **5× (`5 → 1`)** and cuts motor duty cycle from **`78.7%` → `42.7%`** compared to naive continuous P-control.

![Benchmark B6 Chart](benchmarks/results/b6_ptz_chart.png)

---

## Quickstart

```bash
# 1. Create environment & install package
conda env create -f environment.yml
conda activate ezviz-cv
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install ultralytics onnx onnxslim "onnxruntime-gpu==1.23.2" tensorrt scipy
pip install --no-build-isolation --no-deps -e .

# 2. Configure local camera credentials (never committed to git)
cp .env.example .env
# Edit .env with EZVIZ_IP and EZVIZ_PASSWORD (6-char Verification Code)

# 3. Probe camera RTSP + ONVIF PTZ & record sample clips
python scripts/probe_camera.py --test-ptz --record-seconds 20 --tag day

# 4. Export YOLO11s (FP16 & Mixed FP16+INT8) and optional YOLO11s-Pose (FP16) engines
python -m ezviz_cv.inference.exporter --model yolo11s.pt --max-batch 16
python -m ezviz_cv.inference.exporter --model yolo11s-pose.pt --max-batch 8 --skip-int8

# 5. Run live surveillance + Active PTZ + optional Pose Fall Detection & Gesture Control
python scripts/run_live.py --stream main --ptz --pose --pose-gestures --save-events --port 9108
# Open live MJPEG preview: http://127.0.0.1:9108/stream
# Scrape Prometheus metrics: http://127.0.0.1:9108/metrics

# 6. Run test suite (30 unit & integration tests)
pytest -v
```

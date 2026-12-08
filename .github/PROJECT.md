# Project Specification: `ezviz-cv-engine`

## 1. Objective

Build a production-grade, **real-time Computer Vision systems engine** that operates on live IP camera streams from an **EZVIZ CS-TY1 3MP (W1)** and demonstrates end-to-end systems optimization suitable for real home deployment and CV Systems / AI Inference Engineer portfolios.

Rather than wrapping a single model in a naive OpenCV loop, this project focuses on:
- **Zero-copy / GPU-accelerated video ingestion** (NVDEC vs CPU decode).
- **Inference optimization** across PyTorch, ONNX Runtime, and TensorRT (FP32 / FP16 / INT8).
- **Real-time tracking, Re-ID / Face Recognition, and spatial analytics** (ROI, tripwire, loitering, fall/pose triggers).
- **Closed-loop physical hardware actuation** (Active PTZ Auto-Tracking with PID-style smoothing on EZVIZ CS-TY1, subject to local ONVIF/ISAPI vs Cloud API capability verification).
- **Reproducible systems & accuracy benchmarks** (P50/P95/P99 latency, FPS, VRAM, multi-stream saturation, Day vs IR Night robustness).

---

## 2. Target Hardware & Environment

| Component | Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5060 Ti — 16 GB VRAM (Blackwell, Driver `595.99.02`) |
| **CPU** | AMD Ryzen 9 9900X (12 cores / 24 threads) |
| **RAM** | 32 GB System Memory |
| **OS** | Linux |
| **Camera** | EZVIZ CS-TY1 3MP (W1) — 2304×1296 Main / 640×360 Sub, H.264/H.265 RTSP, Pan 340° / Tilt 55°, IR Night Vision (10m), 2-way audio |

### Known Hardware Constraints (EZVIZ CS-TY1)
1. **No custom on-camera NPU deployment:** EZVIZ firmware is closed; the camera acts strictly as a sensor + actuator (video, audio, IR, PTZ motors).
2. **PTZ control protocol variance:** RTSP local LAN streaming is supported once *LAN Live View* is enabled. Local ONVIF/ISAPI PTZ support varies by firmware revision and must be verified in Phase 0; fallback is `pyezvizapi` (Cloud API, ~0.5–1.5s latency).
3. **Avoid competing trackers:** EZVIZ built-in *Smart Tracking* must be disabled when running custom PTZ auto-tracking.

---

## 3. Core Features

### Must-Have (MVP + Portfolio Core)
1. **Resilient RTSP Ingest:** Auto-reconnecting stream reader with latest-frame / bounded ring-buffer semantics (no unbounded frame queue drift) supporting both **CPU decode** and **GPU NVDEC**.
2. **Multi-Backend Inference Abstraction:** Unified interface supporting `PyTorch`, `ONNX Runtime`, and `TensorRT (FP16 / INT8)` for object detection (e.g., YOLO11 / RT-DETR) and optional pose estimation.
3. **Multi-Object Tracking & Re-ID:** ByteTrack / BoT-SORT with lightweight appearance embedding (OSNet / InsightFace for known vs unknown person identification).
4. **Spatial Rules Engine:** Configurable polygons (ROI intrusion), virtual tripwires (line crossing counter), and dwell/loitering timers.
5. **Multi-Stream Stress Harness:** Replay real EZVIZ recordings via MediaMTX as `1 / 4 / 8 / 16` concurrent RTSP streams to measure hardware limits.
6. **Observability & Live Output:** Per-stage latency instrumentation (Prometheus / JSONL logs) + low-latency annotated preview stream (WebRTC/MJPEG/RTSP) and Telegram/Webhook alerts.

### Hardware-Dependent / Stretch Features
7. **Active PTZ Auto-Tracking:** Dead-zone + smoothed Pan/Tilt controller that keeps a selected target (specific person, pet, or intruder) centered, with automatic patrol & home-position return.
8. **C++ / DeepStream Hot Path (Optional):** Port critical TensorRT inference/post-process or NVDEC pipeline to C++ / NVIDIA DeepStream and benchmark Python vs C++ overhead.

---

## 4. Non-Functional Targets (Initial SLOs)

- **Single-stream end-to-end latency (ingest → detect → track → render):** `< 35 ms` P95 on RTX 5060 Ti (Sub-stream or 1080p/2K downscaled).
- **Single-stream TensorRT FP16 inference latency:** `< 5 ms` P95 (640×640 input).
- **24/7 Stability:** Zero memory/VRAM leak over a 12-hour soak test; automatic recovery within `< 5 s` after camera Wi-Fi drop.
- **Reproducibility:** One-command benchmark runner outputting structured JSON/CSV + markdown summary tables.

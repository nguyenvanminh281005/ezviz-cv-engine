# Execution Roadmap: `ezviz-cv-engine`

## Phase 0: Hardware Probe & Camera Verification (Day 1) ✅
- [x] Enable **LAN Live View** / RTSP (`554`) on EZVIZ app (`192.168.1.151`, MAC `ac:1c:26:08:f7:3d`).
- [x] Probe RTSP streams: verified **Main `2304×1296@15fps HEVC`** (`/Streaming/Channels/101`) & **Sub `768×432@10fps HEVC`** (`/Streaming/Channels/102`), AAC 16kHz mono, `hevc_cuvid` NVDEC supported.
- [x] Probe PTZ capabilities: verified **local ONVIF PTZ** (`move_rpc_ms ~139 ms`, `stop_rpc_ms ~66 ms`, no Cloud API needed).
- [x] Capture Day sample lossless `.mp4` clips (`data/samples/day_*_hevc_*.mp4`); capture IR Night clip at night for Day vs IR Night eval.

## Phase 1: Resilient Ingest & NVDEC Benchmark ✅
- [x] Set up Conda `ezviz-cv` environment (Python 3.11, PyTorch `2.11.0+cu128` verified on RTX 5060 Ti Blackwell `sm_120`, OpenCV, PyAV with `hevc_cuvid`, NVML telemetry).
- [x] Implement 4 pluggable decode backends (`opencv_cpu`, `pyav_cpu`, `pyav_nvdec`, `ffmpeg_nvdec`) + `LatestFrameRTSPReader` (bounded size-1 drop-oldest slot & exponential-backoff reconnect watchdog) with 9/9 passing `pytest` tests.
- [x] Run **Benchmark B2** (`benchmarks/results/b2_decode_summary.md` & `b2_decode_chart.png`):
  - Main 2K → `640×360`: `pyav_nvdec` achieves **1,044 FPS / 0.56 ms P95** (6.5× lower CPU than `pyav_cpu`); `ffmpeg_nvdec` achieves **921 FPS / 0.65 ms P95** at only **15.3% CPU** (53× lower CPU).
  - Live EZVIZ RTSP anti-drift (18s @ 140 ms slow consumer): Naive `cv2.VideoCapture` drifted to **9,519 ms** lag vs `LatestFrameRTSPReader` bounded at **8 ms** (143 stale frames dropped).

## Phase 2: Multi-Backend Inference & Tracking Core ✅
- [x] Implement unified detector abstraction across 5 backends: `PyTorch FP32`, `PyTorch FP16`, `ONNX Runtime CUDA`, `TensorRT 11 FP16`, and `TensorRT 11 Q/DQ INT8` (calibrated on real EZVIZ HEVC clips) with stream-ordered CUDA execution (`16/16` passing `pytest` tests).
- [x] Integrate self-contained **ByteTrack** + **Spatial Analytics Engine** (`ROIZone` intrusion, dwell/loitering timer, directed `Tripwire` counter) + instrumented `CVPipeline`.
- [x] Run **Benchmark B1** (`benchmarks/results/b1_inference_summary.md` & `b1_inference_chart.png`):
  - `tensorrt_fp16`: **0.99 ms P50 / 1,008 FPS (bs=1)**, **1,457 FPS (bs=4)**, **99.6% F1 / 0.994 IoU** vs FP32 (clear Pareto winner).
  - `tensorrt_int8` (Q/DQ): **0.91 ms P50 / 1,101 FPS (bs=1)**, **1,816 FPS (bs=4)**, **5.17× speedup** at bs=16 (quantized MinMax calibration trade-off documented honestly).
- [x] Run **Benchmark B3** (`benchmarks/results/b3_pipeline_summary.md` & `b3_pipeline_chart.png`): End-to-end 2K HEVC pipeline drops from **6.95 ms (128 FPS)** baseline to **2.78 ms (294 FPS, P95 3.03 ms)** with `NVDEC + TRT FP16 (640p)`.

## Phase 3: Multi-Stream Scaling, Telemetry & Alerting ✅
- [x] Set up local **MediaMTX** RTSP testbed (`benchmarks/mediamtx/`) replaying real EZVIZ `2304×1296@15fps HEVC` across `1..16` concurrent TCP RTSP streams.
- [x] Implement `MultiStreamEngine` (dynamic micro-batching on TensorRT 11 FP16 with isolated per-stream ByteTrack & Spatial Rules), `EventClipRingBuffer` (pre/post MP4 + JPEG + `EventPayload` JSON contract for Direction A), `EventDispatcher` (cooldown + JSONL + Webhook + Telegram), and `TelemetryHTTPServer` (Prometheus `/metrics` + live MJPEG `/stream`) — `20/20` passing `pytest` tests.
- [x] Run **Benchmark B4** (`benchmarks/results/b4_multistream_summary.md` & `b4_multistream_chart.png`):
  - Meets `< 35 ms` P95 SLO up to **8 concurrent 2K HEVC streams** (**105.9 FPS**, P95 **32.53 ms**, **43.7% CPU**, **13.7% GPU**, **6.1% NVDEC**, **3.2 GB VRAM**).
  - Scales cleanly to **16 concurrent 2K HEVC streams** (**197.2 FPS**, **31.8% GPU**, **15.6% NVDEC**, **5.3 GB / 16 GB VRAM**); `ffmpeg_nvdec` uses **3.9× less CPU** (`78.2%` vs `303.3%`) with higher FPS and lower drop rate than `pyav_cpu`.

## Phase 4: Active PTZ Auto-Tracking, Live App & Portfolio Polish ✅
- [x] Implement thread-safe local `ONVIFPTZClient` (async worker + auto-stop watchdog) & `PTZTrackingController` (sticky lock, ±12% dead-zone, pulse-damped PD control) — `23/23` passing `pytest` tests.
- [x] Build complete live CLI runner `scripts/run_live.py` (live RTSP → NVDEC → TRT FP16 → ByteTrack → Spatial Rules → `--ptz` Auto-Tracking → EventClipRingBuffer → MJPEG `/stream` & Prometheus `/metrics`).
- [x] Run **Benchmark B6** (`benchmarks/results/b6_ptz_summary.md` & `b6_ptz_chart.png`): measured real ONVIF Move RPC (**86.2 ms P50**, Stop **76.5 ms P50**) and slashed end-to-end Command→Visual-Motion latency from **2,092 ms → 584.5 ms P50 (3.6× reduction)** via low-latency RTSP tuning; documented & fixed EZVIZ CS-TY1 single-axis Pan/Tilt firmware quirk.
- [x] Publish full benchmark tables & charts (`B1`, `B2`, `B3`, `B4`, `B5`, `B6`) in `README.md`.
- [x] Record controlled Lit Daylight vs Monochrome IR Night walking clips and run **Benchmark B5** (`benchmarks/results/b5_day_vs_ir_summary.md` & `b5_day_vs_ir_chart.png`): `tensorrt_fp16` maintains **99.5% F1 / 0.994 IoU** (`person` conf P50 **0.869**) in pure monochrome IR (`ChromaSpread = 0.00`), while IR motion blur (`2.5×` lower sharpness) cuts ByteTrack lifespan **2.26×** (`91.0f → 40.3f`).

## Phase 5 (Optional Stretch): C++ / DeepStream Hot Path
- [ ] Implement TensorRT C++ or NVIDIA DeepStream pipeline for the single-stream/multi-stream core and benchmark Python vs C++ latency & CPU overhead.

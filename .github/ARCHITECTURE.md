# System Architecture: `ezviz-cv-engine`

## 1. High-Level Pipeline

```text
                       ┌───────────────────────────────────────────────┐
                       │             EZVIZ CS-TY1 3MP (W1)             │
                       │   Main: 2304x1296  │  Sub: 640x360  │  PTZ    │
                       └──────────┬─────────────────────────────▲──────┘
                                  │ RTSP (LAN)                  │ ONVIF / ISAPI / API
                                  ▼                             │
┌──────────────────────────────────────────────────────────────────────────────┐
│                         ezviz-cv-engine (Linux + RTX 5060 Ti)                │
│                                                                              │
│  [1. Ingest Worker(s)]                                                       │
│     • FFmpeg / PyAV / GStreamer with NVDEC (h264_cuvid / hevc_cuvid)         │
│     • Bounded Latest-Frame Queue (drop-oldest policy to prevent drift)       │
│     • Reconnect watchdog + frame PTS timestamping                            │
│                                      │                                       │
│                                      ▼                                       │
│  [2. Batcher & GPU Preprocess]                                               │
│     • Letterbox resize + normalize (CUDA / Torch / TensorRT preprocess)      │
│     • Dynamic micro-batching for multi-stream mode (1..16 streams)           │
│                                      │                                       │
│                                      ▼                                       │
│  [3. Inference Engine]                                                       │
│     • Pluggable backend: PyTorch | ONNX Runtime | TensorRT (FP16 / INT8)     │
│     • Primary: Object Detection (YOLO11 / RT-DETR)                           │
│     • Secondary (conditional on person crop): Face/Re-ID or Pose             │
│                                      │                                       │
│                                      ▼                                       │
│  [4. Tracker & Analytics]                                                    │
│     • ByteTrack / BoT-SORT per stream                                        │
│     • Spatial Rules: ROI intrusion, tripwire count, loitering, fall detect   │
│                                      │                                       │
│              ┌───────────────────────┼───────────────────────┐               │
│              ▼                       ▼                       ▼               │
│  [5a. PTZ Controller]    [5b. Event & Alert Sink]   [5c. Stream & Metrics]   │
│   • Target selector       • Cooldown & dedup         • Annotated RTSP/WebRTC │
│   • Dead-zone + PID       • Clip ring-buffer (pre/   • Stage latency timers  │
│   • Rate limiter            post event MP4)          • Prometheus / CSV logs │
│   • Auto-home patrol      • Telegram / Webhook       • Live dashboard        │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Key Engineering Decisions

### 2.1 Bounded Drop-Oldest Queues (Anti-Lag Guarantee)
Naive `cv2.VideoCapture` loops accumulate stale frames in internal FFmpeg buffers whenever inference hiccups, causing latency to silently drift from 100 ms to 10+ seconds.
- **Design:** Each stream runs an independent decode thread/process writing into a **size-1 or size-2 latest-frame slot** (with dropped-frame counter telemetry). Real-time processing always sees the freshest frame.

### 2.2 Dual-Stream Strategy (Sub-stream Trigger + Main-stream Crop)
- **Option 1 (Throughput-first):** Run detection on the `640×360` sub-stream (minimal decode/resize overhead), and pull `2304×1296` main-stream frames only for Face Recognition / Re-ID crops and high-res evidence snapshots.
- **Option 2 (Accuracy-first):** Decode `2304×1296` via NVDEC directly on GPU and resize on GPU. Both modes will be benchmarked.

### 2.3 Conditional Secondary Inference (Cascade)
Do not run Face Recognition / Re-ID on every frame for every bounding box.
- Trigger secondary recognition only for **new track IDs**, **unidentified tracks**, or periodically every `N` frames when crop quality (size + sharpness score) exceeds a threshold.

### 2.4 PTZ Control Loop Stability
IP camera motors have inertia and command latency (`50–250 ms` local ONVIF, `500–1500 ms` Cloud API).
- **Dead-zone:** Ignore target center offset within `±12%` of frame width/height to prevent oscillation.
- **Rate limiting & velocity/step clamping:** Cap command frequency and use proportional + damped control.
- **Control mode selection:** Automatically switch between continuous-velocity PTZ (if ONVIF local works) and discrete step-and-settle mode (if only Cloud API is available).

### 2.5 Clean Boundary for Future Direction A (`ezviz-vlm-sentinel`)
`ezviz-cv-engine` emits structured event messages (`EventPayload`: `stream_id`, `track_id`, `event_type`, `timestamp`, `bboxes`, `keyframe_path`, `clip_path`) over a pluggable sink (Redis Stream / ZeroMQ / Local JSONL / Webhook). Direction A can consume these events directly without duplicating ingestion or CV inference.

---

## 3. Proposed Repository Layout

```text
ezviz-cv-engine/
├── .github/
│   ├── PROJECT.md
│   ├── ARCHITECTURE.md
│   ├── BENCHMARKS.md
│   └── ROADMAP.md
├── configs/                  # Camera YAML, ROI polygons, model & benchmark configs
├── src/
│   └── ezviz_cv/
│       ├── ingest/           # CPU/NVDEC RTSP readers, reconnect watchdog, MediaMTX helpers
│       ├── inference/        # PyTorch, ONNX Runtime, TensorRT backends + export scripts
│       ├── tracking/         # ByteTrack, Re-ID / Face embedding, track state manager
│       ├── analytics/        # ROI, tripwire, loitering, pose/fall rules
│       ├── ptz/              # ONVIF/ISAPI/pyezvizapi adapters + dead-zone PID controller
│       ├── telemetry/        # Per-stage timers, GPU/NVML sampler, Prometheus/JSONL exporter
│       └── sinks/            # Annotated stream publisher, event clip saver, Telegram/webhook
├── benchmarks/               # Automated benchmark scripts, MediaMTX stress configs, plotters
├── eval/                     # Mini real-world Day/IR Night dataset scripts & metrics
├── scripts/                  # Phase 0 hardware probe (RTSP + ONVIF + PTZ test), TRT export
├── tests/                    # Unit & integration tests (offline recorded clips)
└── README.md
```

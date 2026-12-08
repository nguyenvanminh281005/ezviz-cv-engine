# Benchmark B6 Results: Local ONVIF PTZ Latency & Controller Stability

- **Date:** `2026-12-08T13:25:24.724634`
- **Camera:** EZVIZ `CS-TY1-R105-1L3WF` (Local ONVIF Port 80 + RTSP HEVC via `ffmpeg_nvdec`)

## 1. Real Physical PTZ Latency (Live Optical-Flow Measurement)

| Metric | Mean (ms) | P50 (ms) | P95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|
| ONVIF `ContinuousMove` RPC | 89.0 | **86.2** | 124.7 | 128.2 |
| ONVIF `Stop` RPC | 85.6 | **76.5** | 126.3 | 135.5 |
| **Command → Visual Motion (End-to-End)** | 563.0 | **584.5** | 659.9 | 680.7 |

*(Static optical-flow noise P95 = `0.05 px/frame`; motion onset threshold = `0.35 px/frame`.)*

## 2. Closed-Loop Control Stability (Using Measured Hardware Delay)

| Controller | Mean Abs Error | Direction Flips (Oscillation) | Motor Duty Cycle |
|---|---:|---:|---:|
| `Naive P (No Dead-Zone / No Pulse)` | 0.275 | **5** | 78.7% |
| `Tuned Dead-Zone PD (Pulse-Damped)` | **0.482** | **1** | **42.7%** |

![Benchmark B6 Chart](b6_ptz_chart.png)

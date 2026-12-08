# Benchmark B2 Results: Video Decode (CPU vs NVDEC) & Live RTSP Anti-Drift

- **Date:** `2026-12-08T12:18:29.271705`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti`
- **CPU:** `AMD Ryzen 9 9900X 12-Core Processor`
- **PyTorch / CUDA:** `torch 2.11.0+cu128 (cuda=12.8, avail=True)`

## 1. Offline Decode Throughput & Latency (EZVIZ CS-TY1 HEVC Clips)

### Workload: Main 2K Full (2304x1296)

| Backend | Output | Throughput (FPS) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Proc CPU % | NVDEC % | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `opencv_cpu` | `2304x1296` | **864.2** | 1.15 | 0.75 | 1.53 | 16.74 | 637.0% | 0.0% | 790 |
| `pyav_cpu` | `2304x1296` | **964.4** | 0.92 | 0.54 | 1.00 | 17.57 | 944.5% | 0.0% | 790 |
| `pyav_nvdec` | `2304x1296` | **765.8** | 0.93 | 0.89 | 0.95 | 1.17 | 404.0% | 20.9% | 998 |
| `ffmpeg_nvdec` | `2304x1296` | **367.8** | 2.51 | 2.04 | 2.75 | 3.88 | 85.4% | 21.1% | 1004 |

### Workload: Main 2K -> 640x360 (Downscale)

| Backend | Output | Throughput (FPS) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Proc CPU % | NVDEC % | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `opencv_cpu` | `640x360` | **782.3** | 1.27 | 0.90 | 1.67 | 15.85 | 658.9% | 0.0% | 790 |
| `pyav_cpu` | `640x360` | **1190.0** | 0.83 | 0.41 | 0.88 | 19.43 | 816.6% | 0.0% | 790 |
| `pyav_nvdec` | `640x360` | **1044.1** | 0.58 | 0.54 | 0.56 | 1.29 | 125.9% | 3.0% | 1010 |
| `ffmpeg_nvdec` | `640x360` | **921.1** | 0.90 | 0.53 | 0.65 | 1.60 | 15.3% | 56.9% | 1012 |

### Workload: Sub Native (768x432)

| Backend | Output | Throughput (FPS) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Proc CPU % | NVDEC % | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `opencv_cpu` | `768x432` | **6194.0** | 0.15 | 0.09 | 0.21 | 1.80 | 423.6% | 48.0% | 790 |
| `pyav_cpu` | `768x432` | **6422.2** | 0.15 | 0.08 | 0.24 | 1.73 | 380.9% | 48.0% | 790 |
| `pyav_nvdec` | `768x432` | **1335.3** | 0.21 | 0.17 | 0.23 | 0.57 | 165.9% | 4.0% | 936 |
| `ffmpeg_nvdec` | `768x432` | **959.3** | 0.77 | 0.21 | 0.35 | 0.52 | 22.7% | 15.7% | 938 |

## 2. Live EZVIZ RTSP Buffer-Drift Test (Anti-Lag Verification)

Simulated heavy inference: **`140 ms/frame`** (~7.1 FPS) on live **15 FPS** EZVIZ Main Stream over **`18s`**.

| Reader | Frames Processed | Frames Dropped | Final Lag (ms) | Max Lag (ms) | P95 Lag (ms) |
|---|---:|---:|---:|---:|---:|
| Naive `cv2.VideoCapture` | 128 | 0 (buffered!) | **9519** | 9519 | 9046 |
| `LatestFrameRTSPReader` (`pyav_nvdec`) | 126 | 143 | **8** | 96 | 87 |

![Benchmark B2 Chart](b2_decode_chart.png)

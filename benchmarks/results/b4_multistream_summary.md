# Benchmark B4 Results: Multi-Stream RTSP Scaling & Saturation (MediaMTX)

- **Date:** `2026-12-08T12:39:20.275453`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti`
- **Source Stream:** Real EZVIZ CS-TY1 `2304×1296@15fps HEVC` replayed via local MediaMTX TCP RTSP
- **Pipeline:** `ffmpeg_nvdec` (CUVID hardware resize → `640×360`) + `TensorRT 11 FP16` dynamic micro-batching + per-stream `ByteTrack` & `SpatialAnalytics`

## 1. Stream Scaling Table (1 → 16 Concurrent 2K HEVC RTSP Streams)

| Streams | Agg FPS | Per-Stream FPS | Avg Batch | Drop % | E2E P50 (ms) | E2E P95 (ms) | Proc CPU % | GPU % | NVDEC % | Peak VRAM (MB) | Power (W) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **13.9** | 13.91 | 1.00 | 6.7% | 3.66 | **5.67** | 15.0% | 2.6% | 1.0% | 1553 | 26.6 |
| **2** | **28.9** | 14.45 | 1.92 | 4.1% | 5.92 | **10.36** | 20.5% | 4.6% | 1.5% | 1794 | 28.2 |
| **4** | **57.6** | 14.41 | 3.70 | 5.0% | 10.45 | **17.68** | 29.6% | 7.3% | 2.9% | 2257 | 31.7 |
| **8** | **105.9** | 13.23 | 6.26 | 11.2% | 19.77 | **32.53** | 43.7% | 13.7% | 6.1% | 3242 | 38.5 |
| **12** | **150.7** | 12.56 | 8.96 | 15.8% | 31.26 | **52.25** | 60.6% | 25.0% | 10.0% | 4210 | 45.2 |
| **16** | **197.2** | 12.32 | 11.79 | 17.6% | 42.59 | **69.17** | 78.2% | 31.8% | 15.6% | 5275 | 52.5 |

## 2. 16-Stream Head-to-Head: CPU Decode vs GPU NVDEC

| Decode Backend | Agg FPS | Per-Stream FPS | Drop % | E2E P95 (ms) | Proc CPU % | NVDEC % | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pyav_cpu` | **182.0** | 11.37 | 24.2% | 72.53 | **303.3%** | 0.0% | 1734 |
| `ffmpeg_nvdec` | **197.2** | 12.32 | 17.6% | 69.17 | **78.2%** | 15.6% | 5275 |

![Benchmark B4 Chart](b4_multistream_chart.png)

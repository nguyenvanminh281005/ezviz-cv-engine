# Benchmark B3 Results: End-to-End Pipeline Stage Breakdown

- **Date:** `2026-12-08T12:33:53.916773`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti`
- **Source Clip:** `day_2304x1296_hevc_20261208_121236.mp4` (EZVIZ CS-TY1 2304×1296 HEVC)

| Pipeline Config | E2E FPS | Decode | Preprocess | Infer | NMS | Track+Rules | Render | **Total P50** | **Total P95** | CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline: OpenCV + PyTorch FP32 (2K)` | **128.3** | 1.08 | 1.62 | 3.25 | 0.57 | 0.06 | 0.37 | **6.88 ms** | **7.83 ms** | 208% |
| `Optimized: NVDEC + TRT FP16 (2K)` | **178.3** | 1.31 | 0.97 | 1.48 | 0.64 | 0.06 | 0.36 | **4.78 ms** | **5.12 ms** | 203% |
| `Optimized: NVDEC + TRT FP16 (640p)` | **294.1** | 0.33 | 0.48 | 1.42 | 0.45 | 0.04 | 0.07 | **2.73 ms** | **3.03 ms** | 129% |
| `Max Speed: NVDEC + TRT INT8 (640p)` | **329.2** | 0.34 | 0.48 | 1.31 | 0.28 | 0.01 | 0.05 | **2.54 ms** | **2.87 ms** | 130% |

![Benchmark B3 Chart](b3_pipeline_chart.png)

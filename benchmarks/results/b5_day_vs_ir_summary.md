# Benchmark B5 Results: Daylight vs IR Night Vision Evaluation

- **Date:** `2026-12-08T23:02:01.099264`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti`
- **Target Class:** `person` | **Eval Conf:** `0.25`

## 1. Image Domain Diagnostics

| Condition | Clip | Frames | Resolution | Mean Luma | RGB Chroma Spread | IR Mode (`< 8.0`) | Sharpness (Laplacian) |
|---|---|---:|---|---:|---:|:---:|---:|
| `daylight` | `day_2304x1296_hevc_20261208_222746.mp4` | 299 | `2304x1296` | 143.5 | **19.29** | No (Color) | 818.8 |
| `night_ir` | `night_ir_2304x1296_hevc_20261208_222524.mp4` | 301 | `2304x1296` | 131.4 | **0.00** | Yes (Monochrome IR) | 322.1 |

## 2. Detection Confidence, Quantization Parity & Tracking Stability

| Condition | Backend | `person` Presence % | `person` Conf P50 (P10) | Dets/Frame | F1 vs FP32 (All) | Mean IoU | Unique Tracks | Mean Span (frames) | Infer P50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `daylight` | `pytorch_fp32` | 91.0% | **0.878** (0.627) | 2.34 | **100.0%** | 1.000 | 3 | 91.0 | 4.37 |
| `daylight` | `tensorrt_fp16` | 91.0% | **0.878** (0.627) | 2.35 | **99.9%** | 0.994 | 3 | 91.0 | 2.64 |
| `daylight` | `tensorrt_int8` | 90.0% | **0.872** (0.629) | 2.23 | **87.3%** | 0.977 | 4 | 68.2 | 2.58 |
| `night_ir` | `pytorch_fp32` | 79.1% | **0.870** (0.678) | 2.89 | **100.0%** | 1.000 | 5 | 48.4 | 4.41 |
| `night_ir` | `tensorrt_fp16` | 79.1% | **0.869** (0.678) | 2.89 | **99.5%** | 0.994 | 6 | 40.3 | 2.70 |
| `night_ir` | `tensorrt_int8` | 78.1% | **0.868** (0.688) | 2.65 | **88.7%** | 0.981 | 4 | 60.0 | 2.56 |

## 3. Confidence Threshold Sensitivity (`tensorrt_fp16`)

| Condition | Conf ≥ 0.25 | Conf ≥ 0.35 | Conf ≥ 0.50 | Conf ≥ 0.65 |
|---|---:|---:|---:|---:|
| `daylight` | 91.0% (0.93/f) | 88.3% (0.89/f) | 85.6% (0.86/f) | 82.6% (0.83/f) |
| `night_ir` | 79.1% (0.80/f) | 78.4% (0.79/f) | 77.1% (0.77/f) | 73.4% (0.73/f) |

![Benchmark B5 Chart](b5_day_vs_ir_chart.png)

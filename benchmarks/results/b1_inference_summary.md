# Benchmark B1 Results: YOLO11s Runtime & Quantization (RTX 5060 Ti 16GB)

- **Date:** `2026-12-08T12:33:43.618368`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti`
- **PyTorch:** `2.11.0+cu128 (cu12.8)` | **TensorRT:** `11.5.0.63` | **ORT:** `1.23.2`

## 1. Batch=1 Latency & Real-Frame Parity (640x640)

| Backend | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (FPS) | Speedup vs FP32 | Peak VRAM (MB) | F1 vs FP32 | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | **2.70** | 3.00 | 3.25 | **365.8** | 1.00x | 1158 | 100.0% | 1.000 |
| `pytorch_fp16` | **1.82** | 2.19 | 2.32 | **535.4** | 1.46x | 1156 | 100.0% | 0.995 |
| `onnxruntime_cuda` | **3.72** | 3.75 | 4.06 | **267.9** | 0.73x | 1368 | 100.0% | 1.000 |
| `tensorrt_fp16` | **0.99** | 1.00 | 1.01 | **1008.1** | 2.76x | 1414 | 99.6% | 0.994 |
| `tensorrt_int8` | **0.91** | 0.91 | 0.92 | **1101.2** | 3.01x | 1406 | 47.3% | 0.927 |

## 2. Multi-Batch Throughput Scaling (FPS)

| Backend | Batch 1 | Batch 4 | Batch 8 | Batch 16 |
|---|---:|---:|---:|---:|
| `pytorch_fp32` | **365.8** | **370.4** | **345.0** | **311.8** |
| `pytorch_fp16` | **535.4** | **651.9** | **636.4** | **589.5** |
| `onnxruntime_cuda` | **267.9** | **305.1** | **292.0** | **265.8** |
| `tensorrt_fp16` | **1008.1** | **1456.7** | **1296.9** | **1164.5** |
| `tensorrt_int8` | **1101.2** | **1815.8** | **1718.5** | **1612.3** |

![Benchmark B1 Chart](b1_inference_chart.png)

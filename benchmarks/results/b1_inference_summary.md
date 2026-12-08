# Benchmark B1 Results: YOLO11s Runtime & Quantization (RTX 5060 Ti 16GB)

- **Date:** `2026-12-08T23:01:46.900678`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti`
- **PyTorch:** `2.11.0+cu128 (cu12.8)` | **TensorRT:** `11.5.0.63` | **ORT:** `1.23.2`

## 1. Batch=1 Latency & Real-Frame Parity (640x640)

| Backend | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (FPS) | Speedup vs FP32 | Peak VRAM (MB) | F1 vs FP32 | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | **2.70** | 3.43 | 3.92 | **359.4** | 1.00x | 1927 | 100.0% | 1.000 |
| `pytorch_fp16` | **1.84** | 2.78 | 2.95 | **515.3** | 1.43x | 1925 | 99.4% | 0.994 |
| `onnxruntime_cuda` | **3.75** | 4.88 | 5.19 | **259.6** | 0.72x | 2137 | 100.0% | 1.000 |
| `tensorrt_fp16` | **0.99** | 1.11 | 2.06 | **980.5** | 2.73x | 2183 | 99.4% | 0.994 |
| `tensorrt_int8` | **0.92** | 0.94 | 1.99 | **1069.9** | 2.98x | 2187 | 88.1% | 0.983 |

## 2. Multi-Batch Throughput Scaling (FPS)

| Backend | Batch 1 | Batch 4 | Batch 8 | Batch 16 |
|---|---:|---:|---:|---:|
| `pytorch_fp32` | **359.4** | **360.1** | **336.6** | **304.0** |
| `pytorch_fp16` | **515.3** | **637.5** | **621.3** | **574.7** |
| `onnxruntime_cuda` | **259.6** | **298.2** | **285.3** | **259.4** |
| `tensorrt_fp16` | **980.5** | **1424.3** | **1269.9** | **1138.5** |
| `tensorrt_int8` | **1069.9** | **1651.8** | **1528.3** | **1356.6** |

![Benchmark B1 Chart](b1_inference_chart.png)

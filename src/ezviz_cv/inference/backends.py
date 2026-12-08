"""Unified multi-backend detector abstraction: PyTorch, ONNX Runtime, and TensorRT.

All backends expose:
  - ``infer_tensor(batch_nchw_fp32)`` : pure device inference timing (for Benchmark B1)
  - ``predict(frames_bgr)``           : full preprocess -> infer -> NMS with stage timings
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ezviz_cv.inference.preprocess import COCO_NAMES, postprocess_yolo, preprocess_batch
from ezviz_cv.inference.types import InferenceOutput


class BaseDetector(ABC):
    backend_name: str = "base"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: Sequence[str] = COCO_NAMES,
    ) -> None:
        self.model_path = Path(model_path)
        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.class_names = class_names

    @abstractmethod
    def infer_raw(self, batch_nchw: np.ndarray | torch.Tensor) -> torch.Tensor | np.ndarray:
        """Run raw forward pass and synchronize device before returning."""

    def warmup(self, batch_size: int = 1, iters: int = 20) -> None:
        dummy = np.zeros((batch_size, 3, self.imgsz, self.imgsz), dtype=np.float32)
        for _ in range(iters):
            self.infer_raw(dummy)

    def predict(self, frames_bgr: Sequence[np.ndarray]) -> InferenceOutput:
        t0 = time.perf_counter()
        batch_np, metas = preprocess_batch(frames_bgr, imgsz=self.imgsz)
        t1 = time.perf_counter()
        raw = self.infer_raw(batch_np)
        t2 = time.perf_counter()
        dets = postprocess_yolo(
            raw,
            metas,
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
            class_names=self.class_names,
        )
        t3 = time.perf_counter()
        return InferenceOutput(
            detections=dets,
            preprocess_ms=(t1 - t0) * 1000.0,
            infer_ms=(t2 - t1) * 1000.0,
            postprocess_ms=(t3 - t2) * 1000.0,
        )


class PyTorchDetector(BaseDetector):
    """Direct PyTorch nn.Module detector (FP32 or FP16) on CUDA."""

    def __init__(
        self,
        model_path: str | Path,
        fp16: bool = False,
        device: str = "cuda:0",
        **kwargs,
    ) -> None:
        super().__init__(model_path, **kwargs)
        from ultralytics import YOLO

        self.fp16 = fp16
        self.backend_name = "pytorch_fp16" if fp16 else "pytorch_fp32"
        self.device = torch.device(device)

        yolo = YOLO(str(self.model_path))
        self.model = yolo.model.to(self.device).eval()
        if hasattr(self.model, "fuse"):
            self.model.fuse()
        if self.fp16:
            self.model.half()
        else:
            self.model.float()

    @torch.inference_mode()
    def infer_raw(self, batch_nchw: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(batch_nchw, np.ndarray):
            x = torch.from_numpy(batch_nchw).to(self.device, non_blocking=True)
        else:
            x = batch_nchw.to(self.device, non_blocking=True)
        if self.fp16:
            x = x.half()
        else:
            x = x.float()

        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        torch.cuda.synchronize(self.device)
        return out


class ONNXRuntimeDetector(BaseDetector):
    """ONNX Runtime detector using CUDAExecutionProvider."""

    backend_name = "onnxruntime_cuda"

    def __init__(self, model_path: str | Path, device_id: int = 0, **kwargs) -> None:
        super().__init__(model_path, **kwargs)
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [
            ("CUDAExecutionProvider", {"device_id": device_id}),
            "CPUExecutionProvider",
        ]
        self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=providers)
        self.active_providers = self.session.get_providers()
        if "CUDAExecutionProvider" not in self.active_providers:
            raise RuntimeError(
                f"ONNXRuntime failed to initialize CUDAExecutionProvider; active={self.active_providers}"
            )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_dtype = (
            np.float16 if "float16" in self.session.get_inputs()[0].type else np.float32
        )

    def infer_raw(self, batch_nchw: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(batch_nchw, torch.Tensor):
            x = batch_nchw.detach().cpu().numpy()
        else:
            x = batch_nchw
        if x.dtype != self.input_dtype:
            x = x.astype(self.input_dtype)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        return out


class TensorRTDetector(BaseDetector):
    """Native TensorRT 10/11 detector using PyTorch CUDA tensors (zero pycuda dependency)."""

    def __init__(
        self,
        model_path: str | Path,
        precision_label: str = "fp16",
        device: str = "cuda:0",
        **kwargs,
    ) -> None:
        super().__init__(model_path, **kwargs)
        import tensorrt as trt

        self.backend_name = f"tensorrt_{precision_label}"
        self.device = torch.device(device)
        self._trt = trt

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine_bytes = self.model_path.read_bytes()
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.model_path}")
        self.context = self.engine.create_execution_context()

        self.input_name: str = ""
        self.output_names: list[str] = []
        self._trt_to_torch_dtype = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT8: torch.int8,
            trt.DataType.INT32: torch.int32,
            trt.DataType.BOOL: torch.bool,
        }
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_names.append(name)

        self.input_dtype = self._trt_to_torch_dtype[
            self.engine.get_tensor_dtype(self.input_name)
        ]
        self._stream = torch.cuda.Stream(device=self.device)
        self._output_buffers: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}

    def _get_outputs(self, input_shape: tuple[int, ...]) -> dict[str, torch.Tensor]:
        if input_shape not in self._output_buffers:
            self.context.set_input_shape(self.input_name, input_shape)
            bufs: dict[str, torch.Tensor] = {}
            for name in self.output_names:
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = self._trt_to_torch_dtype[self.engine.get_tensor_dtype(name)]
                bufs[name] = torch.empty(shape, dtype=dtype, device=self.device)
            self._output_buffers[input_shape] = bufs
        return self._output_buffers[input_shape]

    def infer_raw(self, batch_nchw: np.ndarray | torch.Tensor) -> torch.Tensor:
        with torch.cuda.stream(self._stream):
            if isinstance(batch_nchw, np.ndarray):
                x = torch.from_numpy(batch_nchw).to(
                    device=self.device, dtype=self.input_dtype, non_blocking=True
                )
            else:
                x = batch_nchw.to(device=self.device, dtype=self.input_dtype, non_blocking=True)
            x = x.contiguous()
            in_shape = tuple(x.shape)

            self.context.set_input_shape(self.input_name, in_shape)
            outputs = self._get_outputs(in_shape)
            self.context.set_tensor_address(self.input_name, x.data_ptr())
            for name, buf in outputs.items():
                self.context.set_tensor_address(name, buf.data_ptr())
            ok = self.context.execute_async_v3(stream_handle=self._stream.cuda_stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")
        self._stream.synchronize()
        return outputs[self.output_names[0]]


def create_detector(
    backend: str,
    model_path: str | Path,
    imgsz: int = 640,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
) -> BaseDetector:
    if backend == "pytorch_fp32":
        return PyTorchDetector(
            model_path, fp16=False, imgsz=imgsz, conf_thres=conf_thres, iou_thres=iou_thres
        )
    if backend == "pytorch_fp16":
        return PyTorchDetector(
            model_path, fp16=True, imgsz=imgsz, conf_thres=conf_thres, iou_thres=iou_thres
        )
    if backend == "onnxruntime_cuda":
        return ONNXRuntimeDetector(
            model_path, imgsz=imgsz, conf_thres=conf_thres, iou_thres=iou_thres
        )
    if backend == "tensorrt_fp16":
        return TensorRTDetector(
            model_path, precision_label="fp16", imgsz=imgsz, conf_thres=conf_thres, iou_thres=iou_thres
        )
    if backend == "tensorrt_int8":
        return TensorRTDetector(
            model_path, precision_label="int8", imgsz=imgsz, conf_thres=conf_thres, iou_thres=iou_thres
        )
    raise ValueError(f"Unknown detector backend: {backend}")

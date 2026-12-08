"""YOLO11-Pose TensorRT 11 / PyTorch detector with GPU NMS and keypoint decoding."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torchvision

from ezviz_cv.inference.backends import BaseDetector, PyTorchDetector, TensorRTDetector
from ezviz_cv.inference.preprocess import preprocess_batch
from ezviz_cv.pose.types import PoseDetection, PoseOutput


def postprocess_yolo_pose(
    raw_output: torch.Tensor | np.ndarray,
    metas: Sequence[tuple[float, tuple[float, float], tuple[int, int]]],
    conf_thres: float = 0.35,
    iou_thres: float = 0.45,
    max_det: int = 30,
    num_keypoints: int = 17,
) -> list[list[PoseDetection]]:
    """Decode Ultralytics YOLO11-Pose raw output [B, 4+1+17*3, N] -> [B, 56, N]."""
    pred = torch.from_numpy(raw_output) if isinstance(raw_output, np.ndarray) else raw_output
    if pred.dtype != torch.float32:
        pred = pred.float()
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    # [B, 56, N] -> [B, N, 56]
    pred = pred.transpose(1, 2)

    expected_dim = 5 + num_keypoints * 3
    if pred.shape[-1] < expected_dim:
        raise ValueError(
            f"Unexpected YOLO-Pose output channel dim {pred.shape[-1]} (expected >= {expected_dim})"
        )

    results: list[list[PoseDetection]] = []
    for i in range(pred.shape[0]):
        p = pred[i]  # [N, 56]
        scores = p[:, 4]
        keep_mask = scores >= conf_thres
        if not torch.any(keep_mask):
            results.append([])
            continue

        p_kept = p[keep_mask]
        boxes = p_kept[:, :4]
        sc = p_kept[:, 4]
        kpts = p_kept[:, 5 : 5 + num_keypoints * 3].reshape(-1, num_keypoints, 3)

        xyxy = torch.empty_like(boxes)
        half_w = boxes[:, 2] * 0.5
        half_h = boxes[:, 3] * 0.5
        xyxy[:, 0] = boxes[:, 0] - half_w
        xyxy[:, 1] = boxes[:, 1] - half_h
        xyxy[:, 2] = boxes[:, 0] + half_w
        xyxy[:, 3] = boxes[:, 1] + half_h

        keep = torchvision.ops.nms(xyxy, sc, iou_thres)[:max_det]
        xyxy_np = xyxy[keep].detach().cpu().numpy()
        sc_np = sc[keep].detach().cpu().numpy()
        kpts_np = kpts[keep].detach().cpu().numpy()

        ratio, (dw, dh), (orig_h, orig_w) = metas[i]
        frame_poses: list[PoseDetection] = []
        for box, conf, kp in zip(xyxy_np, sc_np, kpts_np):
            x1 = float(np.clip((box[0] - dw) / ratio, 0.0, orig_w))
            y1 = float(np.clip((box[1] - dh) / ratio, 0.0, orig_h))
            x2 = float(np.clip((box[2] - dw) / ratio, 0.0, orig_w))
            y2 = float(np.clip((box[3] - dh) / ratio, 0.0, orig_h))

            kp_scaled = kp.copy()
            kp_scaled[:, 0] = np.clip((kp_scaled[:, 0] - dw) / ratio, 0.0, orig_w)
            kp_scaled[:, 1] = np.clip((kp_scaled[:, 1] - dh) / ratio, 0.0, orig_h)
            kp_scaled[:, 2] = np.clip(kp_scaled[:, 2], 0.0, 1.0)

            frame_poses.append(
                PoseDetection(
                    xyxy=(x1, y1, x2, y2),
                    conf=float(conf),
                    keypoints=kp_scaled.astype(np.float32),
                )
            )
        results.append(frame_poses)
    return results


class PoseDetector:
    """Unified YOLO11-Pose detector supporting TensorRT 11 FP16 and PyTorch FP16/FP32."""

    def __init__(
        self,
        backend: str,
        model_path: str | Path,
        imgsz: int = 640,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
    ) -> None:
        self.backend_name = backend
        self.model_path = Path(model_path)
        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        self._engine: BaseDetector
        if backend == "tensorrt_fp16":
            self._engine = TensorRTDetector(
                self.model_path, precision_label="fp16", imgsz=imgsz, conf_thres=conf_thres
            )
        elif backend == "pytorch_fp16":
            self._engine = PyTorchDetector(
                self.model_path, fp16=True, imgsz=imgsz, conf_thres=conf_thres
            )
        elif backend == "pytorch_fp32":
            self._engine = PyTorchDetector(
                self.model_path, fp16=False, imgsz=imgsz, conf_thres=conf_thres
            )
        else:
            raise ValueError(f"Unsupported pose backend: {backend}")

    def warmup(self, batch_size: int = 1, iters: int = 20) -> None:
        self._engine.warmup(batch_size=batch_size, iters=iters)

    def infer_raw(self, batch_nchw: np.ndarray | torch.Tensor) -> torch.Tensor | np.ndarray:
        return self._engine.infer_raw(batch_nchw)

    def predict(self, frames_bgr: Sequence[np.ndarray]) -> PoseOutput:
        t0 = time.perf_counter()
        batch_np, metas = preprocess_batch(frames_bgr, imgsz=self.imgsz)
        t1 = time.perf_counter()
        raw = self._engine.infer_raw(batch_np)
        t2 = time.perf_counter()
        poses = postprocess_yolo_pose(
            raw,
            metas,
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
        )
        t3 = time.perf_counter()
        return PoseOutput(
            poses=poses,
            preprocess_ms=(t1 - t0) * 1000.0,
            infer_ms=(t2 - t1) * 1000.0,
            postprocess_ms=(t3 - t2) * 1000.0,
        )

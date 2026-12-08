"""Shared YOLO letterbox preprocessing and GPU/CPU NMS postprocessing.

Keeping preprocess and postprocess identical across PyTorch, ONNX Runtime, and
TensorRT guarantees apples-to-apples latency and accuracy comparisons.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch
import torchvision

from ezviz_cv.inference.types import Detection

COCO_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


def letterbox_bgr(
    img: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad BGR image while preserving aspect ratio."""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (dw, dh)


def preprocess_batch(
    frames_bgr: Sequence[np.ndarray],
    imgsz: int = 640,
) -> tuple[np.ndarray, list[tuple[float, tuple[float, float], tuple[int, int]]]]:
    """Convert BGR frames into NCHW float32 RGB normalized [0, 1] numpy batch."""
    metas: list[tuple[float, tuple[float, float], tuple[int, int]]] = []
    batch = np.empty((len(frames_bgr), 3, imgsz, imgsz), dtype=np.float32)

    for i, img in enumerate(frames_bgr):
        orig_hw = (img.shape[0], img.shape[1])
        lb, ratio, pad = letterbox_bgr(img, new_shape=imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        # HWC uint8 -> CHW float32 [0, 1]
        batch[i] = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
        metas.append((ratio, pad, orig_hw))

    return np.ascontiguousarray(batch), metas


def postprocess_yolo(
    raw_output: torch.Tensor | np.ndarray,
    metas: Sequence[tuple[float, tuple[float, float], tuple[int, int]]],
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    max_det: int = 100,
    class_names: Sequence[str] = COCO_NAMES,
) -> list[list[Detection]]:
    """Decode Ultralytics YOLO11 raw output [B, 4+C, N] with class-aware NMS."""
    if isinstance(raw_output, np.ndarray):
        pred = torch.from_numpy(raw_output)
    else:
        pred = raw_output

    # Ensure float32 on current device (GPU NMS when already on CUDA)
    if pred.dtype != torch.float32:
        pred = pred.float()

    # [B, 4+C, N] -> [B, N, 4+C]
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    pred = pred.transpose(1, 2)

    results: list[list[Detection]] = []
    for i in range(pred.shape[0]):
        p = pred[i]  # [N, 4+C]
        boxes_cxcywh = p[:, :4]
        cls_scores = p[:, 4:]
        scores, cls_ids = cls_scores.max(dim=1)

        keep_mask = scores >= conf_thres
        if not torch.any(keep_mask):
            results.append([])
            continue

        boxes = boxes_cxcywh[keep_mask]
        scores = scores[keep_mask]
        cls_ids = cls_ids[keep_mask]

        # cx, cy, w, h -> x1, y1, x2, y2
        xyxy = torch.empty_like(boxes)
        half_w = boxes[:, 2] * 0.5
        half_h = boxes[:, 3] * 0.5
        xyxy[:, 0] = boxes[:, 0] - half_w
        xyxy[:, 1] = boxes[:, 1] - half_h
        xyxy[:, 2] = boxes[:, 0] + half_w
        xyxy[:, 3] = boxes[:, 1] + half_h

        keep = torchvision.ops.batched_nms(xyxy, scores, cls_ids, iou_thres)[:max_det]
        xyxy_np = xyxy[keep].detach().cpu().numpy()
        scores_np = scores[keep].detach().cpu().numpy()
        cls_np = cls_ids[keep].detach().cpu().numpy()

        ratio, (dw, dh), (orig_h, orig_w) = metas[i]
        dets: list[Detection] = []
        for box, sc, cid in zip(xyxy_np, scores_np, cls_np):
            x1 = float(np.clip((box[0] - dw) / ratio, 0.0, orig_w))
            y1 = float(np.clip((box[1] - dh) / ratio, 0.0, orig_h))
            x2 = float(np.clip((box[2] - dw) / ratio, 0.0, orig_w))
            y2 = float(np.clip((box[3] - dh) / ratio, 0.0, orig_h))
            c = int(cid)
            lbl = class_names[c] if 0 <= c < len(class_names) else str(c)
            dets.append(Detection(xyxy=(x1, y1, x2, y2), conf=float(sc), class_id=c, label=lbl))
        results.append(dets)

    return results

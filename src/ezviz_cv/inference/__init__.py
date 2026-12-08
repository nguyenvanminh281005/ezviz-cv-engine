"""Multi-backend object detection inference package."""

from ezviz_cv.inference.backends import (
    BaseDetector,
    ONNXRuntimeDetector,
    PyTorchDetector,
    TensorRTDetector,
    create_detector,
)
from ezviz_cv.inference.preprocess import COCO_NAMES, letterbox_bgr, postprocess_yolo, preprocess_batch
from ezviz_cv.inference.types import Detection, InferenceOutput

__all__ = [
    "BaseDetector",
    "COCO_NAMES",
    "Detection",
    "InferenceOutput",
    "ONNXRuntimeDetector",
    "PyTorchDetector",
    "TensorRTDetector",
    "create_detector",
    "letterbox_bgr",
    "postprocess_yolo",
    "preprocess_batch",
]

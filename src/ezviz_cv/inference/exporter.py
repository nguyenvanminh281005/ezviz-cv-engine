"""Model exporter for TensorRT 11 Strongly-Typed workflow on Blackwell (RTX 5060 Ti).

Pipeline:
  1. PyTorch YOLO11 -> Dynamic FP32 ONNX (`*_dynamic.onnx`)
  2. PyTorch YOLO11 -> Dynamic FP16 ONNX (`*_fp16_dynamic.onnx`) -> Strongly-Typed TRT FP16 Engine
  3. Dynamic FP32 ONNX -> Static Q/DQ INT8 ONNX (`*_int8_qdq.onnx`, Entropy-calibrated on real
     EZVIZ CS-TY1 frames, quantizing Conv ops while preserving FP32 Detect box decoding)
     -> Strongly-Typed TRT INT8 Engine
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import onnx

from ezviz_cv.ingest import create_decoder
from ezviz_cv.inference.preprocess import preprocess_batch


def collect_calibration_frames(
    clip_paths: Sequence[Path],
    max_frames: int = 120,
    imgsz: int = 640,
) -> np.ndarray:
    """Sample evenly spaced frames from real EZVIZ clips for Q/DQ INT8 PTQ calibration."""
    frames: list[np.ndarray] = []
    per_clip = max(1, max_frames // max(len(clip_paths), 1))
    for clip in clip_paths:
        raw_frames: list[np.ndarray] = []
        with create_decoder("pyav_nvdec", str(clip)) as dec:
            for pkt in dec.frames():
                raw_frames.append(pkt.frame)
        if not raw_frames:
            continue
        indices = np.linspace(0, len(raw_frames) - 1, min(per_clip, len(raw_frames)), dtype=int)
        for idx in indices:
            frames.append(raw_frames[int(idx)])
    if not frames:
        rng = np.random.default_rng(42)
        return rng.random((max_frames, 3, imgsz, imgsz), dtype=np.float32)

    batch, _ = preprocess_batch(frames[:max_frames], imgsz=imgsz)
    return batch


def export_onnx_dynamic(
    pt_path: Path,
    onnx_path: Path,
    imgsz: int = 640,
    half: bool = False,
    opset: int = 17,
) -> Path:
    """Export Ultralytics YOLO .pt weights to dynamic-batch ONNX (FP32 or FP16)."""
    from ultralytics import YOLO

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(pt_path))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        dynamic=True,
        half=half,
        device=0 if half else "cpu",
        simplify=True,
        opset=opset,
    )
    exported_path = Path(exported)
    if exported_path.resolve() != onnx_path.resolve():
        onnx_path.write_bytes(exported_path.read_bytes())
    return onnx_path


DEFAULT_INT8_EXCLUDE_PREFIXES: tuple[str, ...] = (
    "/model.0/",   # Input stem (high dynamic range)
    "/model.1/",   # Early spatial downsample
    "/model.10/",  # C2PSA spatial attention block
    "/model.13/",  # Top-down FPN fusion
    "/model.16/",  # P3 neck output
    "/model.19/",  # P4 neck output
    "/model.22/",  # P5 neck output
    "/model.23/",  # Detect / Pose head & DFL box decoding
)


def _convert_qdq_fp32_to_fp16(src_onnx: Path, dst_onnx: Path) -> Path:
    """Convert unquantized FP32 ops in a Q/DQ ONNX graph to FP16 for TRT 11 Mixed FP16+INT8."""
    from onnxruntime.transformers import float16

    model = onnx.load(str(src_onnx))
    m16 = float16.convert_float_to_float16(
        model,
        keep_io_types=False,
        op_block_list=["Resize", "Upsample", "NonMaxSuppression", "TopK"],
    )
    onnx.save(m16, str(dst_onnx))
    return dst_onnx


def quantize_onnx_int8_qdq(
    fp32_onnx_path: Path,
    qdq_onnx_path: Path,
    calib_data: np.ndarray,
    exclude_prefixes: Sequence[str] = DEFAULT_INT8_EXCLUDE_PREFIXES,
    calib_method: str = "percentile",
    mixed_fp16: bool = True,
) -> Path:
    """Apply sensitivity-guided Mixed-Precision FP16+INT8 Q/DQ quantization calibrated on real clips."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    model_proto = onnx.load(str(fp32_onnx_path))
    input_name = model_proto.graph.input[0].name
    all_convs = [n.name for n in model_proto.graph.node if n.op_type == "Conv"]
    nodes_to_exclude = [
        name for name in all_convs if any(name.startswith(p) for p in exclude_prefixes)
    ]

    class _EZVIZCalibReader(CalibrationDataReader):
        def __init__(self, data: np.ndarray, in_name: str) -> None:
            self._data = data
            self._in_name = in_name
            self._idx = 0

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self._idx >= len(self._data):
                return None
            sample = self._data[self._idx : self._idx + 1]
            self._idx += 1
            return {self._in_name: np.ascontiguousarray(sample, dtype=np.float32)}

        def rewind(self) -> None:
            self._idx = 0

    method_map = {
        "percentile": CalibrationMethod.Percentile,
        "entropy": CalibrationMethod.Entropy,
        "minmax": CalibrationMethod.MinMax,
    }
    cal_method = method_map[calib_method.lower()]
    extra_opts: dict[str, object] = {
        "ActivationSymmetric": True,
        "WeightSymmetric": True,
        "AddQDQPairToWeight": True,
        "QuantizeBias": False,
        "DedicatedQDQPair": True,
    }
    if cal_method == CalibrationMethod.Percentile:
        extra_opts["CalibTensorRangeSymmetric"] = True

    qdq_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp32_qdq = qdq_onnx_path.with_suffix(".fp32_tmp.onnx") if mixed_fp16 else qdq_onnx_path
    quantize_static(
        model_input=str(fp32_onnx_path),
        model_output=str(tmp_fp32_qdq),
        calibration_data_reader=_EZVIZCalibReader(calib_data, input_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=cal_method,
        op_types_to_quantize=["Conv"],
        per_channel=True,
        nodes_to_exclude=nodes_to_exclude,
        extra_options=extra_opts,
    )
    if mixed_fp16:
        _convert_qdq_fp32_to_fp16(tmp_fp32_qdq, qdq_onnx_path)
        tmp_fp32_qdq.unlink(missing_ok=True)
    return qdq_onnx_path


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    imgsz: int = 640,
    min_batch: int = 1,
    opt_batch: int = 4,
    max_batch: int = 16,
    workspace_gb: float = 4.0,
    strongly_typed: bool = True,
) -> Path:
    """Build a dynamic-batch TensorRT 11 engine from FP32, FP16, or Q/DQ INT8 ONNX."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = (
        (1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        if strongly_typed and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
        else 0
    )
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))

    in_tensor = network.get_input(0)
    in_name = in_tensor.name
    profile = builder.create_optimization_profile()
    profile.set_shape(
        in_name,
        (min_batch, 3, imgsz, imgsz),
        (opt_batch, 3, imgsz, imgsz),
        (max_batch, 3, imgsz, imgsz),
    )
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT engine build failed for {onnx_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    return engine_path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Export YOLO11 to ONNX, TRT FP16, and TRT INT8.")
    parser.add_argument("--model", default="yolo11s.pt", help="Model name or .pt path")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--out-dir", default=str(repo_root / "models"))
    parser.add_argument("--calib-frames", type=int, default=80)
    parser.add_argument("--calib-method", choices=["percentile", "entropy", "minmax"], default="percentile")
    parser.add_argument("--skip-int8", action="store_true", help="Export ONNX + TRT FP16 only (skip INT8)")
    parser.add_argument("--force", action="store_true", help="Rebuild existing artifacts")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pt_path = Path(args.model)
    if not pt_path.is_absolute():
        candidate = out_dir / args.model
        pt_path = candidate if candidate.exists() else Path(args.model)
    stem = pt_path.stem

    onnx_fp32 = out_dir / f"{stem}_dynamic.onnx"
    onnx_fp16 = out_dir / f"{stem}_fp16_dynamic.onnx"
    onnx_int8 = out_dir / f"{stem}_int8_qdq.onnx"
    fp16_engine = out_dir / f"{stem}_fp16.engine"
    int8_engine = out_dir / f"{stem}_int8.engine"

    if not args.skip_int8:
        if args.force or not onnx_fp32.exists():
            print(f"[1/4] Exporting FP32 dynamic ONNX -> {onnx_fp32}")
            export_onnx_dynamic(pt_path, onnx_fp32, imgsz=args.imgsz, half=False)
        else:
            print(f"[1/4] Reusing existing {onnx_fp32.name}")

    if args.force or not onnx_fp16.exists():
        print(f"[2/4] Exporting FP16 dynamic ONNX -> {onnx_fp16}")
        export_onnx_dynamic(pt_path, onnx_fp16, imgsz=args.imgsz, half=True)
    else:
        print(f"[2/4] Reusing existing {onnx_fp16.name}")

    if args.force or not fp16_engine.exists():
        print(f"[3/4] Building Strongly-Typed TensorRT FP16 engine (batch 1..{args.max_batch}) -> {fp16_engine}")
        build_trt_engine(onnx_fp16, fp16_engine, imgsz=args.imgsz, max_batch=args.max_batch, strongly_typed=True)
    else:
        print(f"[3/4] Reusing existing {fp16_engine.name}")

    if not args.skip_int8 and (args.force or not int8_engine.exists()):
        samples = sorted((repo_root / "data" / "samples").glob("*2304x1296*.mp4")) or sorted(
            (repo_root / "data" / "samples").glob("*.mp4")
        )
        print(
            f"[4/4] Quantizing Mixed FP16+INT8 Q/DQ ({args.calib_method}) on {len(samples)} EZVIZ clips "
            f"& building TRT INT8 engine -> {int8_engine}"
        )
        calib_data = collect_calibration_frames(samples, max_frames=args.calib_frames, imgsz=args.imgsz)
        quantize_onnx_int8_qdq(
            onnx_fp32,
            onnx_int8,
            calib_data,
            calib_method=args.calib_method,
            mixed_fp16=True,
        )
        del calib_data
        build_trt_engine(onnx_int8, int8_engine, imgsz=args.imgsz, max_batch=args.max_batch, strongly_typed=True)
    elif not args.skip_int8:
        print(f"[4/4] Reusing existing {int8_engine.name}")

    print("Export complete!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Extracted from CV-System develop @ 3e081db5bcb54145e73f9735f2a383ad37ccf1e2
#!/usr/bin/env python3
"""Export the project's two Ultralytics YOLO models to TensorRT FP16 (default) or FP32 engines.

Run from the repository root:
  python tracking/tools/export_yolo_tensorrt.py --which all --device 0

Build with TensorRT >= 11 on the target NVIDIA GPU. Keep .pt files as rollback.
Spatial dimensions remain dynamic for rectangular letterboxing, bounded by imgsz;
only batch may grow to the configured maximum. Workspace never scales the profile.
A working engine is replaced only after a successful build and profile validation.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import sys


TRACKING_DIR = Path(__file__).resolve().parents[1] / "models"
if str(TRACKING_DIR) not in sys.path:
    sys.path.insert(0, str(TRACKING_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=("all", "car", "plate"), default="all")
    parser.add_argument(
        "--car-model",
        type=Path,
        default=TRACKING_DIR / "vehicle" / "1809_best.pt",
    )
    parser.add_argument(
        "--plate-model",
        type=Path,
        default=TRACKING_DIR / "plate" / "best_yolo26.pt",
    )
    parser.add_argument("--device", default="0", help="TensorRT build GPU, e.g. 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument(
        "--car-batch", type=int, default=9,
        help="Maximum batch for the controller's cross-camera vehicle detector",
    )
    parser.add_argument(
        "--plate-batch", type=int, default=16,
        help="Maximum plate-detector batch; must match the runtime TensorRT engine profile",
    )
    parser.add_argument(
        "--workspace", type=float, default=4.0,
        help="TensorRT workspace in GiB; reduce if engine building runs out of GPU memory",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def export_one(label: str, source: Path, *, device: str, imgsz: int,
               batch: int, workspace: float, precision: str, overwrite: bool) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"{label} checkpoint not found: {source}")
    if batch < 1 or imgsz < 32 or imgsz % 32:
        raise ValueError("batch must be >= 1; imgsz must be >= 32 and divisible by 32")

    destination = source.with_suffix(".engine")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"{destination} already exists. Move it or pass --overwrite."
        )

    from ultralytics import YOLO

    import onnx
    import tensorrt as trt

    if int(trt.__version__.split(".")[0]) < 11:
        raise RuntimeError("This bounded-profile exporter requires TensorRT >= 11.")

    print(
        f"[EXPORT] {label}: {source} -> {destination}; {precision.upper()}; "
        f"batch=1..{batch}, spatial=32..{imgsz}, optimum={imgsz}x{imgsz}",
        flush=True,
    )
    # Keep Ultralytics' graph export and TensorRT-11 precision conversion, but
    # build the profile explicitly: workspace must never expand image dimensions.
    model = YOLO(str(source))
    onnx_path = Path(str(model.export(
        format="onnx", device=device, imgsz=imgsz, batch=batch,
        dynamic=True, half=False, simplify=True, verbose=True,
    )))
    graph = onnx.load(str(onnx_path), load_external_data=False)
    metadata = {}
    for item in graph.metadata_props:
        try:
            metadata[item.key] = json.loads(item.value)
        except (ValueError, TypeError):
            try:
                metadata[item.key] = ast.literal_eval(item.value)
            except (ValueError, SyntaxError):
                metadata[item.key] = item.value
    del graph
    metadata.update(batch=batch, imgsz=[imgsz, imgsz])
    metadata.setdefault("args", {}).update(
        dynamic=True, batch=batch, workspace=workspace,
        quantize=16 if precision == "fp16" else None,
    )
    shape_min = (1, 3, 32, 32)
    shape_opt = (batch, 3, imgsz, imgsz)
    shape_max = shape_opt
    metadata["bounded_input_profile"] = {
        "min": shape_min, "opt": shape_opt, "max": shape_max,
    }
    if precision == "fp16":
        from ultralytics.utils.export.engine import modelopt_quantize_onnx
        onnx_path = Path(modelopt_quantize_onnx(
            str(onnx_path), quantize=16, shape=shape_opt, dynamic=True,
        ))

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parsing failed: {errors}")
    if network.num_inputs != 1:
        raise RuntimeError("Expected a single BCHW image input.")
    inp = network.get_input(0)
    if tuple(inp.shape) != (-1, 3, -1, -1):
        raise RuntimeError(f"Unexpected image input: {inp.name} {inp.shape}")
    config = builder.create_builder_config()
    if workspace <= 0:
        raise ValueError("workspace must be positive (GiB)")
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace * 1024**3))
    profile = builder.create_optimization_profile()
    # TensorRT 11 set_shape() returns None on success, not a boolean.
    profile.set_shape(inp.name, shape_min, shape_opt, shape_max)
    configured = [tuple(s) for s in profile.get_shape(inp.name)]
    if configured != [shape_min, shape_opt, shape_max]:
        raise RuntimeError(f"TensorRT profile differs from requested bounds: {configured}")
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("TensorRT could not add the bounded image profile.")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT build failed; previous engine was preserved.")

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("Built engine could not be deserialized.")
    actual = [tuple(s) for s in engine.get_tensor_profile_shape(inp.name, 0)]
    if actual != [shape_min, shape_opt, shape_max]:
        raise RuntimeError(f"Unexpected built profile: {actual}")
    print(f"[PROFILE] {inp.name} min/opt/max={actual}", flush=True)
    print(f"[MEMORY] context_GiB={engine.device_memory_size_v2 / 1024**3:.3f}", flush=True)
    # Never truncate the working engine before a successful build and validation.
    temporary = destination.with_suffix(".engine.tmp")
    try:
        header = json.dumps(metadata).encode("utf-8")
        with temporary.open("wb") as output:
            output.write(len(header).to_bytes(4, "little"))
            output.write(header)
            output.write(bytes(plan))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"[OK] {label}: {destination} ({destination.stat().st_size / 1024**2:.1f} MiB)")
    return destination


def main() -> int:
    args = parse_args()
    try:
        print(f"[PRECISION] requested TensorRT precision: {args.precision.upper()}")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this Python environment.")
        device_index = int(args.device)
        if device_index < 0 or device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"GPU {device_index} requested, but {torch.cuda.device_count()} CUDA GPU(s) are available."
            )
        print(f"[GPU] {torch.cuda.get_device_name(device_index)}")
        targets = []
        if args.which in ("all", "car"):
            targets.append(("vehicle YOLO", args.car_model, args.car_batch))
        if args.which in ("all", "plate"):
            targets.append(("plate YOLO", args.plate_model, args.plate_batch))
        for label, path, batch in targets:
            export_one(
                label, path, device=args.device, imgsz=args.imgsz, batch=batch,
                workspace=args.workspace, precision=args.precision,
                overwrite=args.overwrite,
            )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print("\nTensorRT export completed. Validate detections and tracking before switching production paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

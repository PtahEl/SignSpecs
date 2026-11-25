"""Build TensorRT engines from the ONNX models (run ON the RTX PC or Jetson; engines are GPU-specific).

    python -m ml.export_tensorrt models/static_letters.onnx  --fp16
    python -m ml.export_tensorrt models/fingerspell_ctc.onnx --fp16 --min-t 8 --opt-t 90 --max-t 300

Writes models/<name>.engine next to the ONNX (git-ignored). The server can use the engine
directly, or skip this step and let onnxruntime's TensorrtExecutionProvider build and cache it
(see server/README.md). If the TensorRT Python package is missing, the equivalent trtexec command
is printed instead.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def trtexec_cmd(onnx: Path, engine: Path, fp16: bool, shapes: tuple | None) -> str:
    cmd = f"trtexec --onnx={onnx} --saveEngine={engine}"
    if fp16:
        cmd += " --fp16"
    if shapes:
        mn, op, mx = shapes
        cmd += f" --minShapes=input:{mn} --optShapes=input:{op} --maxShapes=input:{mx}"
    return cmd


def build(onnx: Path, fp16: bool, shapes: tuple | None, workspace_gb: float) -> Path:
    engine = onnx.with_suffix(".engine")
    try:
        import tensorrt as trt
    except ImportError:
        print("tensorrt Python package not installed. Equivalent command:")
        print(" ", trtexec_cmd(onnx, engine, fp16, shapes))
        if shutil.which("trtexec") is None:
            print("(trtexec is in the TensorRT zip's bin/ folder)")
        sys.exit(1)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx.read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if shapes:
        prof = builder.create_optimization_profile()
        prof.set_shape("input", *[tuple(int(v) for v in s.split("x")) for s in shapes])
        config.add_optimization_profile(prof)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        sys.exit("engine build failed")
    engine.write_bytes(serialized)
    print(f"wrote {engine}")
    return engine


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", type=Path)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--min-t", type=int, default=None, help="dynamic time axis (fingerspell model only)")
    ap.add_argument("--opt-t", type=int, default=90)
    ap.add_argument("--max-t", type=int, default=300)
    ap.add_argument("--workspace-gb", type=float, default=2.0)
    a = ap.parse_args()
    shapes = None
    if a.min_t is not None:
        shapes = (f"1x{a.min_t}x63", f"1x{a.opt_t}x63", f"1x{a.max_t}x63")
    build(a.onnx, a.fp16, shapes, a.workspace_gb)


if __name__ == "__main__":
    main()

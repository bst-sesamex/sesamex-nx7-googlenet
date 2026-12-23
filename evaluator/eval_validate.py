#!/usr/bin/env python3
"""Compare GoogLeNet FP32 CPU logits with saved FP16 board logits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

INPUT_SHAPE = (1, 3, 224, 224)
OUTPUT_SHAPE = (1, 1000)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tensor(path, dtype, shape):
    expected = int(np.prod(shape))
    data = np.fromfile(path, dtype=dtype)
    if data.size != expected or path.stat().st_size != expected * np.dtype(dtype).itemsize:
        raise ValueError(f"{path}: expected {expected} elements of {dtype}")
    data = data.reshape(shape)
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: tensor contains NaN or Inf")
    return data


def infer_cpu(weights, input_path):
    import torch
    import torchvision
    from torchvision.models import googlenet

    inputs = read_tensor(input_path, "<f2", INPUT_SHAPE).astype(np.float32)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = googlenet(weights=None, aux_logits=True, transform_input=True, init_weights=False)
    model.load_state_dict(checkpoint, strict=True)
    model.aux_logits = False
    model.aux1 = None
    model.aux2 = None
    model.to(device="cpu", dtype=torch.float32).eval()
    with torch.inference_mode():
        output = model(torch.from_numpy(inputs)).detach().cpu().numpy()
    if output.shape != OUTPUT_SHAPE or not np.isfinite(output).all():
        raise ValueError(f"unexpected CPU output shape or values: {output.shape}")
    return output.astype("<f4"), {"torch": torch.__version__, "torchvision": torchvision.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cpu", type=Path, help="saved FP32 CPU logits")
    source.add_argument("--weights", type=Path, help="original GoogLeNet checkpoint")
    parser.add_argument("--input", type=Path, help="compiled FP16 linear input; required with --weights")
    parser.add_argument("--save-cpu", type=Path, help="new path for regenerated CPU logits")
    parser.add_argument("--board", type=Path, required=True, help="saved FP16 board logits")
    parser.add_argument("--output", type=Path, help="new JSON output path; defaults to stdout only")
    args = parser.parse_args()
    if args.weights and not args.input:
        parser.error("--input is required with --weights")
    if args.cpu and (args.input or args.save_cpu):
        parser.error("--input and --save-cpu apply only with --weights")
    for path in (args.save_cpu, args.output):
        if path and path.exists():
            parser.error(f"output already exists: {path}")

    board = read_tensor(args.board, "<f2", OUTPUT_SHAPE).astype(np.float64)
    if args.cpu:
        cpu = read_tensor(args.cpu, "<f4", OUTPUT_SHAPE).astype(np.float64)
        source_info = {"cpu_file": str(args.cpu), "cpu_sha256": sha256(args.cpu)}
    else:
        cpu_float32, versions = infer_cpu(args.weights, args.input)
        cpu = cpu_float32.astype(np.float64)
        source_info = {
            "weights": str(args.weights), "weights_sha256": sha256(args.weights),
            "input": str(args.input), "input_sha256": sha256(args.input),
            "input_dtype": "float16 little-endian converted to float32",
            "transform_input": True, "versions": versions,
        }
        if args.save_cpu:
            with args.save_cpu.open("xb") as stream:
                stream.write(cpu_float32.tobytes())
            source_info["cpu_file"] = str(args.save_cpu)
            source_info["cpu_sha256"] = sha256(args.save_cpu)
    a, b = cpu.ravel(), board.ravel()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    diff = a - b
    result = {
        "status": "MEASURED",
        "scope": "CPU FP32 logits vs board FP16 logits; common input provenance must be checked separately",
        "shape": list(OUTPUT_SHAPE), "board_file": str(args.board),
        "board_sha256": sha256(args.board), "cpu_source": source_info,
        "cosine": float(np.dot(a, b) / norm) if norm else None,
        "mae": float(np.mean(np.abs(diff))),
    }
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()

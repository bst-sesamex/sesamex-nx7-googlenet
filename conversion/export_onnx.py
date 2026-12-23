#!/usr/bin/env python3
"""Export a torchvision GoogLeNet checkpoint and compare it with ONNX Runtime."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torchvision.models import googlenet


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.batch_size, args.height, args.width) <= 0:
        parser.error("input dimensions must be positive")
    if not args.weights.is_file():
        parser.error("weights file does not exist")
    if args.output.exists() or args.report.exists():
        parser.error("output or report already exists; choose new paths")
    if not args.output.parent.is_dir() or not args.report.parent.is_dir():
        parser.error("output and report parent directories must already exist")

    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    # The pretrained factory loads auxiliary heads first, then removes them.
    model = googlenet(weights=None, aux_logits=True, transform_input=True, init_weights=False)
    load_result = model.load_state_dict(state, strict=True)
    model.aux_logits = False
    model.aux1 = None
    model.aux2 = None
    model.eval()
    rng = np.random.default_rng(args.seed)
    data = rng.standard_normal((args.batch_size, 3, args.height, args.width)).astype(np.float32)
    with torch.inference_mode():
        reference = model(torch.from_numpy(data)).cpu().numpy()
        # Exclusive creation prevents replacing a previous result. A failed export
        # may leave a partial file; retain it and choose a new output for a retry.
        with args.output.open("xb") as stream:
            torch.onnx.export(model, (torch.from_numpy(data),), stream,
                              input_names=["input"], output_names=["logits"],
                              opset_version=args.opset, dynamo=False)
    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    output = session.run(["logits"], {"input": data})[0]
    if reference.shape != output.shape or not np.isfinite(reference).all() or not np.isfinite(output).all():
        raise ValueError("output shape mismatch or non-finite values")
    a, b = reference.astype(np.float64).ravel(), output.astype(np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    report = {
        "weights": args.weights.name, "weights_sha256": sha256(args.weights),
        "onnx": args.output.name, "onnx_sha256": sha256(args.output),
        "input": {"name": "input", "shape": list(data.shape), "dtype": "float32", "seed": args.seed,
                  "source": "numpy default_rng standard_normal"},
        "output": {"name": "logits", "shape": list(reference.shape), "dtype": str(reference.dtype)},
        "opset": args.opset, "transform_input": True, "aux_logits": False,
        "load_result": str(load_result), "onnx_checker": "PASS",
        "pytorch_vs_onnx": {"mae": float(np.mean(np.abs(a - b))),
                            "max_abs": float(np.max(np.abs(a - b))),
                            "cosine": float(np.dot(a, b) / denom) if denom else None},
        "versions": {"torch": torch.__version__, "onnx": onnx.__version__,
                     "onnxruntime": ort.__version__, "numpy": np.__version__},
    }
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

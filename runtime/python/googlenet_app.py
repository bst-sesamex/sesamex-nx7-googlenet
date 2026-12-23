#!/usr/bin/env python3
"""Single-image GoogLeNet NX-7100-D032-L classification demo."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from bsnn_runtime import BSNNModel, BSNN_TENSOR_FP16

INPUT_SIZE = 224
CLASS_COUNT = 1000
TOPK = 5
MEAN = 0.5
STD = 0.5


def new_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=False)


def preprocess(image: np.ndarray):
    side = min(image.shape[0], image.shape[1])
    x = (image.shape[1] - side) // 2
    y = (image.shape[0] - side) // 2
    crop = image[y:y + side, x:x + side].copy()
    resized = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]
    return crop, nchw.astype(np.float16)


def top5(logits: np.ndarray, labels):
    values = logits.reshape(-1).astype(np.float64)
    shifted = values - np.max(values)
    probs = np.exp(shifted)
    probs /= probs.sum()
    indices = np.argsort(-probs)[:TOPK]
    return [
        {
            "rank": rank + 1,
            "class_id": int(index),
            "label": labels[int(index)],
            "logit": float(values[index]),
            "probability": float(probs[index]),
            "probability_percent": float(probs[index] * 100.0),
        }
        for rank, index in enumerate(indices)
    ]


def draw_panel(image, results, output):
    panel = np.full((760, 1400, 3), 248, dtype=np.uint8)
    scale = min(600 / image.shape[1], 620 / image.shape[0])
    shown = cv2.resize(image, (max(1, int(image.shape[1] * scale)),
                               max(1, int(image.shape[0] * scale))),
                       interpolation=cv2.INTER_AREA)
    x = 30 + (600 - shown.shape[1]) // 2
    y = 70 + (620 - shown.shape[0]) // 2
    panel[y:y + shown.shape[0], x:x + shown.shape[1]] = shown
    cv2.putText(panel, "Original input", (30, 42), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(panel, "GoogLeNet ImageNet Top-5", (700, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    for i, item in enumerate(results):
        y = 130 + i * 114
        width = max(1, int(item["probability"] * 620))
        cv2.rectangle(panel, (700, y), (1320, y + 62), (225, 225, 225), -1)
        cv2.rectangle(panel, (700, y), (min(1320, 700 + width), y + 62),
                      (190, 105, 35), -1)
        text = f"{item['rank']}. class_id={item['class_id']} {item['label']}"
        cv2.putText(panel, text, (700, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.putText(panel, f"{item['probability_percent']:.2f}%", (710, y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(output), panel):
        raise RuntimeError(f"failed to write {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--topk", type=int, default=TOPK)
    args = parser.parse_args()
    if args.topk != TOPK:
        parser.error("this example supports --topk 5 only")
    output = Path(args.output)
    new_dir(output)
    labels = Path(args.labels).read_text(encoding="utf-8").splitlines()
    if len(labels) != CLASS_COUNT:
        raise ValueError("labels file must contain 1000 lines")
    start = time.perf_counter()
    model = BSNNModel(args.model)
    model_init_ms = (time.perf_counter() - start) * 1000.0
    try:
        start = time.perf_counter()
        image = cv2.imread(args.image, cv2.IMREAD_COLOR)
        read_ms = (time.perf_counter() - start) * 1000.0
        if image is None:
            raise FileNotFoundError(args.image)
        start = time.perf_counter()
        crop, input_fp16 = preprocess(image)
        preprocess_ms = (time.perf_counter() - start) * 1000.0
        input_fp16.tofile(output / "input_fp16.bin")
        cv2.imwrite(str(output / "input_original.jpg"), image)
        cv2.imwrite(str(output / "input_crop.jpg"), crop)
        start = time.perf_counter()
        raw_outputs = model.inference([input_fp16.tobytes()])
        inference_ms = (time.perf_counter() - start) * 1000.0
        if len(raw_outputs) != 1:
            raise RuntimeError(f"expected one output, got {len(raw_outputs)}")
        attr = model.out_attrs[0]
        dtype = np.float16 if attr.dtype == BSNN_TENSOR_FP16 else np.float32
        raw = np.frombuffer(raw_outputs[0], dtype=dtype).copy()
        if raw.size != CLASS_COUNT:
            raise RuntimeError(f"expected {CLASS_COUNT} logits, got {raw.size}")
        raw.astype(np.float16).tofile(output / "output_logits_fp16.bin")
        results = top5(raw, labels)
        (output / "top5.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        draw_panel(image, results, output / "result_panel.jpg")
        timing = {
            "read_ms": read_ms,
            "preprocess_ms": preprocess_ms,
            "model_init_ms": model_init_ms,
            "inference_ms": inference_ms,
            "bsnn_run_wait_ms": model.last_infer_ms,
            "visualization_and_save_ms": (time.perf_counter() - start) * 1000.0,
            "input_shape": [1, 3, 224, 224],
            "output_shape": [1, 1000],
            "input_dtype": "float16",
            "output_dtype": "float16",
        }
        (output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
        print(f"-> bsnn model inference time : {model.last_infer_ms:.3f} ms")
        print(f"-> Inference FPS: {1000.0 / model.last_infer_ms:.2f}")
        print(f"saved result directory: {output}")
    finally:
        model.close()


if __name__ == "__main__":
    main()

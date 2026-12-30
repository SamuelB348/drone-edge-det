"""Run YOLOX in Python, as a reference for the C++ program.

Follows YOLOX's own evaluation code (preproc, postprocess and the default
settings of yolox_base.py), rewritten with NumPy to avoid needing PyTorch.
One deliberate difference: boxes are trimmed to the image, as in C++.

Writes the same JSON format as cpp/src/evaluate_folder.cpp.

Usage:
    python tools/yolox_reference.py models/yolox_s.onnx data/coco/images ref.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

STRIDES = (8, 16, 32)


def preprocess(image, size):
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_width, new_height = int(width * scale), int(height * scale)
    padded = np.full((size, size, 3), 114, dtype=np.uint8)
    padded[:new_height, :new_width] = cv2.resize(
        image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    return padded.transpose(2, 0, 1)[None].astype(np.float32), scale


def decode(output, size):
    """Return boxes as x1, y1, x2, y2 in the network input, scores and classes."""
    has_p2 = len(output) != sum((size // s) ** 2 for s in STRIDES)
    level_strides = STRIDES + (4,) if has_p2 else STRIDES
    grids, strides = [], []
    for stride in level_strides:
        n = size // stride
        rows, cols = np.mgrid[:n, :n]
        grids.append(np.stack([cols, rows], axis=-1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    grids, strides = np.concatenate(grids), np.concatenate(strides)

    centers = (output[:, :2] + grids) * strides
    sizes = np.exp(output[:, 2:4]) * strides
    boxes = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1)
    classes = output[:, 5:].argmax(axis=1)
    return boxes, output[:, 4] * output[:, 5:].max(axis=1), classes


def nms(boxes, scores, threshold):
    """Return the indices to keep, for boxes of a single class."""
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order, keep = np.argsort(-scores, kind="stable"), []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        top_left = np.maximum(boxes[best, :2], boxes[rest, :2])
        bottom_right = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        shared = np.clip(bottom_right - top_left, 0, None).prod(axis=1)
        order = rest[shared / (areas[best] + areas[rest] - shared) <= threshold]
    return keep


def detect(session, image, score_threshold, iou_threshold):
    size = session.get_inputs()[0].shape[2]
    tensor, scale = preprocess(image, size)
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
    boxes, scores, classes = decode(output, size)

    mask = scores >= score_threshold
    boxes, scores, classes = boxes[mask], scores[mask], classes[mask]
    results = []
    for class_id in np.unique(classes):
        of_class = np.flatnonzero(classes == class_id)
        for i in of_class[nms(boxes[of_class], scores[of_class], iou_threshold)]:
            limits = [image.shape[1], image.shape[0]] * 2
            x1, y1, x2, y2 = (float(v) for v in np.clip(boxes[i] / scale, 0, limits))
            if x2 > x1 and y2 > y1:
                results.append({"class_id": int(class_id), "score": float(scores[i]),
                                "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--score", type=float, default=0.01)
    parser.add_argument("--iou", type=float, default=0.65)
    args = parser.parse_args()

    session = onnxruntime.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    paths = sorted(p for p in args.images.iterdir() if p.suffix in (".jpg", ".png"))
    detections = []
    for n, path in enumerate(paths, start=1):
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"Could not read {path}")
        detections += [{"file_name": path.name, **d}
                       for d in detect(session, image, args.score, args.iou)]
        if n % 50 == 0 or n == len(paths):
            print(f"{n}/{len(paths)} images")
    args.output.write_text(json.dumps(detections))


if __name__ == "__main__":
    main()

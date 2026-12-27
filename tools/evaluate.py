"""Score detections on VisDrone: AP, AP50, AP_S, AP_M, AP_L.

Every backend (PyTorch, ONNX Runtime, TensorRT) must be scored by this script.

Protocol:
- Up to 500 detections per image: drone images often hold more than 100 objects,
  which is the COCO default.
- Boxes are in ORIGINAL image pixels, so "small" (< 32x32) means the same
  objects whatever the network input resolution.
- Boxes at least half covered by ignored regions are dropped, for both
  detections and ground truth.

This follows the VisDrone rules but is not the official MATLAB toolkit, so
expect small differences from published numbers.

Detections use the COCO result format:
    [{"image_id": 1, "category_id": 4, "bbox": [x, y, w, h], "score": 0.9}, ...]

Usage:
    python tools/evaluate.py val.json detections.json
"""
import argparse
import contextlib
import copy
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

MAX_DETS = 500
IGNORE_COVERAGE = 0.5


def ignore_integrals(gt):
    """Per image with ignored regions, the integral image of their union."""
    regions = defaultdict(list)
    for region in gt.get("ignore_regions", []):
        regions[region["image_id"]].append(region["bbox"])

    sizes = {im["id"]: (im["height"], im["width"]) for im in gt["images"]}
    integrals = {}
    for image_id, boxes in regions.items():
        mask = np.zeros(sizes[image_id], dtype=np.int64)
        for x, y, w, h in boxes:
            mask[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)] = 1
        integrals[image_id] = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return integrals


def is_ignored(box, integral):
    if integral is None:
        return False
    height, width = integral.shape[0] - 1, integral.shape[1] - 1
    x, y, w, h = box
    x1, x2 = np.clip(np.round([x, x + w]).astype(int), 0, width)
    y1, y2 = np.clip(np.round([y, y + h]).astype(int), 0, height)
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return False
    covered = (integral[y2, x2] - integral[y1, x2]
               - integral[y2, x1] + integral[y1, x1])
    return bool(covered / area >= IGNORE_COVERAGE)


def evaluate(gt, detections):
    """Return a dict of metrics in percent. NaN means no such ground truth."""
    integrals = ignore_integrals(gt)

    def keep(items):
        return [copy.copy(i) for i in items
                if not is_ignored(i["bbox"], integrals.get(i["image_id"]))]

    gt = {**gt, "annotations": keep(gt["annotations"])}
    detections = keep(detections)
    if not detections:
        raise ValueError("No detections left to evaluate")

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        coco_eval = COCOeval(coco_gt, coco_gt.loadRes(detections), "bbox")
        coco_eval.params.maxDets = [MAX_DETS]
        coco_eval.evaluate()
        coco_eval.accumulate()

    # Read the precision array directly: pycocotools' summarize() assumes the
    # default maxDets. Axes: IoU, recall, class, area range, maxDets.
    precision = coco_eval.eval["precision"][..., 0]

    def mean_ap(area, iou=slice(None)):
        values = precision[iou, :, :, area]
        values = values[values > -1]
        return 100 * float(values.mean()) if values.size else float("nan")

    metrics = {"AP": mean_ap(0), "AP50": mean_ap(0, 0),
               "AP_S": mean_ap(1), "AP_M": mean_ap(2), "AP_L": mean_ap(3)}
    names = {c["id"]: c["name"] for c in gt["categories"]}
    for k, category_id in enumerate(coco_eval.params.catIds):
        values = precision[:, :, k, 0]
        values = values[values > -1]
        metrics[f"AP/{names[category_id]}"] = (
            100 * float(values.mean()) if values.size else float("nan"))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ground_truth")
    parser.add_argument("detections")
    parser.add_argument("--save", help="also write the metrics to this JSON file")
    args = parser.parse_args()

    metrics = evaluate(json.loads(Path(args.ground_truth).read_text()),
                       json.loads(Path(args.detections).read_text()))
    for name, value in metrics.items():
        print(f"{name:<20} {value:6.2f}")
    if args.save:
        Path(args.save).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

"""Find the images where one model does better than another, and draw both.

A detection is correct if it has the right class and an IoU of at least 0.5 with an
object that isn't already matched. Images are ranked by the correct detections gained,
minus the wrong ones added. For each one, the script saves the area with the largest
gain, for both models. Correct boxes are green, or light blue in the "after" image if
the first model missed the object. Wrong boxes aren't drawn, only counted in the table.

Both detection files use the format of cpp/src/evaluate_folder.cpp.

Usage:
    python tools/find_examples.py val.json before.json after.json IMAGES OUTPUT_FOLDER
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from compare_ap import to_coco
from evaluate import ignore_integrals, is_ignored

# The values used by cpp/src/detect.cpp
SCORE = 0.3
NMS_IOU = 0.45

GREEN, LIGHT_BLUE = (80, 220, 60), (255, 210, 60)   # BGR
CROP = (640, 400)   # width and height, in pixels of the original image
ZOOM = 2


def iou(a, b):
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / (a[2] * a[3] + b[2] * b[3] - shared)


def by_image(items, integrals):
    groups = defaultdict(list)
    for item in items:
        if not is_ignored(item["bbox"], integrals.get(item["image_id"])):
            groups[item["image_id"]].append(item)
    return groups


def judge(detections, objects):
    """Return the detections as (box, id of the object found, or None if wrong)."""
    kept = []
    for d in sorted(detections, key=lambda d: -d["score"]):
        if all(d["category_id"] != k["category_id"] or iou(d["bbox"], k["bbox"]) <= NMS_IOU
               for k in kept):
            kept.append(d)

    free, result = list(objects), []
    for d in kept:
        same_class = [o for o in free if o["category_id"] == d["category_id"]]
        best = max(same_class, key=lambda o: iou(d["bbox"], o["bbox"]), default=None)
        if best is not None and iou(d["bbox"], best["bbox"]) >= 0.5:
            free.remove(best)
            result.append((d["bbox"], best["id"]))
        else:
            result.append((d["bbox"], None))
    return result


def value(judged, area=None):
    """Correct minus wrong detections, for the boxes centred in the area."""
    total = 0
    for (x, y, w, h), found in judged:
        if area is None or (area[0] <= x + w / 2 < area[0] + CROP[0]
                            and area[1] <= y + h / 2 < area[1] + CROP[1]):
            total += -1 if found is None else 1
    return total


def best_area(before, after, width, height):
    """Return the top-left corner of the crop with the largest gain."""
    corners = [(x, y) for y in range(0, max(height - CROP[1], 0) + 1, 40)
               for x in range(0, max(width - CROP[0], 0) + 1, 40)]
    return max(corners, key=lambda c: value(after, c) - value(before, c))


def draw(image, judged, corner, already_found):
    x0, y0 = corner
    crop = image[y0:y0 + CROP[1], x0:x0 + CROP[0]]
    crop = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
    for (x, y, w, h), found in judged:
        if found is None:
            continue
        p1 = (round((x - x0) * ZOOM), round((y - y0) * ZOOM))
        p2 = (round((x + w - x0) * ZOOM), round((y + h - y0) * ZOOM))
        cv2.rectangle(crop, p1, p2, GREEN if found in already_found else LIGHT_BLUE, 2)
    return crop


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()

    gt = json.loads(args.ground_truth.read_text())
    integrals = ignore_integrals(gt)
    objects = by_image(gt["annotations"], integrals)
    models = []
    for path in (args.before, args.after):
        shown = [d for d in json.loads(path.read_text()) if d["score"] >= SCORE]
        models.append(by_image(to_coco(shown, gt), integrals))

    results = []
    for info in gt["images"]:
        before, after = (judge(m[info["id"]], objects[info["id"]]) for m in models)
        results.append((value(after) - value(before), info, before, after))
    results.sort(key=lambda r: -r[0])

    gains = np.array([r[0] for r in results])
    print(f"Better on {(gains > 0).sum()} images, equal on {(gains == 0).sum()}, "
          f"worse on {(gains < 0).sum()}\n")

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"{'':<4}{'image':<34}{'objects':>8}{'correct':>14}{'wrong':>12}")
    for rank, (_, info, before, after) in enumerate(results[:args.count], 1):
        right = [sum(found is not None for _, found in judged) for judged in (before, after)]
        wrong = [len(judged) - r for judged, r in zip((before, after), right)]
        print(f"{rank:<4}{info['file_name']:<34}{len(objects[info['id']]):>8}"
              f"{f'{right[0]} -> {right[1]}':>14}{f'{wrong[0]} -> {wrong[1]}':>12}")

        image = cv2.imread(str(args.images / info["file_name"]))
        corner = best_area(before, after, info["width"], info["height"])
        already_found = {found for _, found in before}
        for name, judged in (("before", before), ("after", after)):
            cv2.imwrite(str(args.output / f"{rank}_{name}.jpg"),
                        draw(image, judged, corner, already_found))


if __name__ == "__main__":
    main()
"""Compare the AP of two detection files, for example C++ against Python.

Both use the format of cpp/src/evaluate_folder.cpp: file_name, class_id, bbox
and score. Class n is the n-th category of the annotations, in order of id.

Usage:
    python tools/compare_ap.py data/coco/gt.json cpp.json ref.json
"""
import argparse
import json
from pathlib import Path

from evaluate import evaluate

METRICS = ("AP", "AP50", "AP_S", "AP_M", "AP_L")


def to_coco(detections, gt):
    """Replace file names and class numbers by the ids used in the annotations."""
    image_ids = {im["file_name"]: im["id"] for im in gt["images"]}
    category_ids = sorted(c["id"] for c in gt["categories"])
    unknown = {d["file_name"] for d in detections} - set(image_ids)
    if unknown:
        raise SystemExit(f"{len(unknown)} images aren't in the annotations, "
                         f"for example {min(unknown)}")
    return [{"image_id": image_ids[d["file_name"]],
             "category_id": category_ids[d["class_id"]],
             "bbox": d["bbox"], "score": d["score"]} for d in detections]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("detections", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.1)
    args = parser.parse_args()

    gt = json.loads(args.ground_truth.read_text())
    ours, reference = (json.loads(p.read_text()) for p in (args.detections, args.reference))
    a, b = evaluate(gt, to_coco(ours, gt)), evaluate(gt, to_coco(reference, gt))

    print(f"{'':<12}{'detections':>12}{'reference':>12}{'difference':>12}")
    print(f"{'boxes':<12}{len(ours):>12}{len(reference):>12}{len(ours) - len(reference):>+12}")
    for m in METRICS:
        print(f"{m:<12}{a[m]:>12.2f}{b[m]:>12.2f}{a[m] - b[m]:>+12.2f}")
    worst = max(abs(a[m] - b[m]) for m in METRICS if a[m] == a[m] or b[m] == b[m])
    passed = worst <= args.tolerance
    print(f"\n{'PASS' if passed else 'FAIL'}: largest difference {worst:.2f}, "
          f"limit {args.tolerance}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

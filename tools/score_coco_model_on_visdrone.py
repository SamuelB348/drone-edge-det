"""Score a model trained on COCO on VisDrone: the "before training" figure.

COCO and VisDrone don't have the same classes. Six match closely enough; the
model can't find the other four (people, van, tricycle, awning-tricycle),
so their AP is 0. Detections of COCO classes with no match are ignored.

The detections come from cpp/src/evaluate_folder.cpp.

Usage:
    python tools/score_coco_model_on_visdrone.py data/visdrone_val.json detections.json
"""
import argparse
import json
from pathlib import Path

from compare_ap import METRICS, to_coco
from evaluate import evaluate

# COCO class number -> VisDrone name, both as the model and the dataset define them.
MATCHES = {0: "pedestrian", 1: "bicycle", 2: "car", 3: "motor", 5: "bus", 7: "truck"}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("detections", type=Path)
    args = parser.parse_args()

    gt = json.loads(args.ground_truth.read_text())
    names = [c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
    detections = [{**d, "class_id": names.index(MATCHES[d["class_id"]])}
                  for d in json.loads(args.detections.read_text()) if d["class_id"] in MATCHES]
    scores = evaluate(gt, to_coco(detections, gt))

    print(f"{len(detections)} detections in the six matching classes\n")
    for metric in METRICS:
        print(f"{metric:<18}{scores[metric]:>7.2f}")
    print()
    for name in names:
        note = "" if name in MATCHES.values() else "   no COCO class"
        print(f"{name:<18}{scores['AP/' + name]:>7.2f}{note}")


if __name__ == "__main__":
    main()

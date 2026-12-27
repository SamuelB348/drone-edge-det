"""Convert VisDrone-DET annotations to one COCO-style JSON file.

VisDrone line format:
    left, top, width, height, score, category, truncation, occlusion

- category 0, or score 0: ignored area. Stored under "ignore_regions".
- category 1..10: the ten evaluated classes.
- category 11 ("others"): not evaluated, skipped.

Usage:
    python tools/visdrone_to_coco.py VisDrone2019-DET-val val.json
"""
import argparse
import json
from pathlib import Path

from PIL import Image

CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]


def parse_line(line):
    """Return (box, score, category), or None for a blank line."""
    fields = [f for f in line.strip().split(",") if f]
    if not fields:
        return None
    x, y, w, h, score, category = (int(float(f)) for f in fields[:6])
    return [x, y, w, h], score, category


def convert(split_dir):
    split_dir = Path(split_dir)
    image_paths = sorted((split_dir / "images").glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg files in {split_dir / 'images'}")

    images, annotations, ignore_regions = [], [], []
    for image_id, path in enumerate(image_paths, start=1):
        with Image.open(path) as im:
            width, height = im.size
        images.append({"id": image_id, "file_name": path.name,
                       "width": width, "height": height})

        text = (split_dir / "annotations" / f"{path.stem}.txt").read_text()
        for line in text.splitlines():
            parsed = parse_line(line)
            if parsed is None:
                continue
            box, score, category = parsed
            if box[2] <= 0 or box[3] <= 0:
                continue
            if category == 0 or score == 0:
                ignore_regions.append({"image_id": image_id, "bbox": box})
            elif 1 <= category <= len(CLASSES):
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id,
                    "category_id": category, "bbox": box,
                    "area": box[2] * box[3], "iscrowd": 0,
                })

    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES, 1)],
        "ignore_regions": ignore_regions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split_dir", help="folder with images/ and annotations/")
    parser.add_argument("output", help="output JSON path")
    args = parser.parse_args()

    data = convert(args.split_dir)
    Path(args.output).write_text(json.dumps(data))
    print(f"{len(data['images'])} images, {len(data['annotations'])} objects, "
          f"{len(data['ignore_regions'])} ignored regions -> {args.output}")


if __name__ == "__main__":
    main()

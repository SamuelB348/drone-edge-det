"""Download a small part of COCO val2017: images and annotations.

Creates <output>/images/ and <output>/gt.json, for tools/compare_ap.py.
The first run downloads all the annotations (about 250 MB), then only the
images needed. Run it again to resume.

Usage:
    python tools/get_coco_subset.py data/coco --count 500
"""
import argparse
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANNOTATIONS_FILE = "annotations/instances_val2017.json"


def download(url, path):
    """Download to a temporary name first, so that a partial file is never kept."""
    if path.exists():
        return
    partial = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.rename(path)


def select(coco, count):
    """Keep the first `count` images by id, with their annotations."""
    images = sorted(coco["images"], key=lambda im: im["id"])[:count]
    ids = {im["id"] for im in images}
    return {
        "images": images,
        "annotations": [
            {k: a[k] for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")}
            for a in coco["annotations"] if a["image_id"] in ids],
        "categories": coco["categories"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=500, help="5000 for the whole val set")
    args = parser.parse_args()

    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    print("Annotations...")
    archive = args.output / "annotations.zip"
    download(ANNOTATIONS_URL, archive)
    with zipfile.ZipFile(archive) as z:
        subset = select(json.loads(z.read(ANNOTATIONS_FILE)), args.count)
    (args.output / "gt.json").write_text(json.dumps(subset))

    # Images from a previous, larger subset would add detections with no annotations.
    wanted = {im["file_name"] for im in subset["images"]}
    extra = [p.name for p in image_dir.glob("*.jpg") if p.name not in wanted]
    if extra:
        raise SystemExit(f"{image_dir} holds {len(extra)} images outside this subset. "
                         "Use another output folder.")

    print(f"{len(subset['images'])} images...")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda im: download(im["coco_url"], image_dir / im["file_name"]),
                      subset["images"]))
    print(f"Done: {len(subset['images'])} images, {len(subset['annotations'])} objects")


if __name__ == "__main__":
    main()

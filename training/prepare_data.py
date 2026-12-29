"""Download VisDrone and arrange it the way YOLOX expects.

Usage:
    python training/prepare_data.py            # train and val
    python training/prepare_data.py val        # val only, for a quick test
"""
import json
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from visdrone_to_coco import convert

BASE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
DATA = REPO / "data"
OUTPUT = DATA / "visdrone"
NUM_IMAGES = {"train": 6471, "val": 548}


def prepare_split(split):
    name = f"VisDrone2019-DET-{split}"
    archive = DATA / f"{name}.zip"
    folder = DATA / name
    DATA.mkdir(exist_ok=True)

    # Download under a temporary name, so an interrupted download is never kept
    if not archive.exists():
        print(f"Downloading {name}...")
        partial = DATA / f"{name}.zip.part"
        urlretrieve(f"{BASE_URL}/{name}.zip", partial)
        partial.rename(archive)

    # Unzip
    if not folder.exists():
        print(f"Unzipping {name}...")
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA)

    # Convert the annotations
    coco = convert(folder)
    found, expected = len(coco["images"]), NUM_IMAGES[split]
    if found != expected:
        raise SystemExit(f"{name}: {found} images instead of {expected}. "
                         f"Delete {folder} and try again.")
    annotations = OUTPUT / "annotations" / f"{split}.json"
    annotations.parent.mkdir(parents=True, exist_ok=True)
    annotations.write_text(json.dumps(coco))

    # Link the images under the name YOLOX expects
    link = OUTPUT / f"{split}2017"
    if not link.exists():
        link.symlink_to(folder / "images")

    print(f"{split}: {found} images, {len(coco['annotations'])} objects")


if __name__ == "__main__":
    for split in sys.argv[1:] or ["train", "val"]:
        prepare_split(split)
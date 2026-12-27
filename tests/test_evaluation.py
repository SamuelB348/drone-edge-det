import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from evaluate import evaluate
from visdrone_to_coco import convert


def make_gt(boxes, ignore=()):
    return {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 1000, "height": 1000}],
        "annotations": [
            {"id": i, "image_id": 1, "category_id": 4, "bbox": list(b),
             "area": b[2] * b[3], "iscrowd": 0} for i, b in enumerate(boxes, 1)],
        "categories": [{"id": 4, "name": "car"}],
        "ignore_regions": [{"image_id": 1, "bbox": list(b)} for b in ignore],
    }


def make_dets(boxes, score=0.9):
    return [{"image_id": 1, "category_id": 4, "bbox": list(b), "score": score}
            for b in boxes]


def test_perfect_detections_score_100_in_the_right_size_bins():
    boxes = [(10, 10, 20, 20), (200, 200, 60, 60)]
    m = evaluate(make_gt(boxes), make_dets(boxes))
    assert m["AP"] == pytest.approx(100)
    assert m["AP_S"] == pytest.approx(100)
    assert m["AP_M"] == pytest.approx(100)
    assert m["AP_L"] != m["AP_L"]  # NaN: no large object


def test_missing_the_small_object_only_hurts_ap_s():
    boxes = [(10, 10, 20, 20), (200, 200, 60, 60)]
    m = evaluate(make_gt(boxes), make_dets(boxes[1:]))
    assert m["AP_S"] == pytest.approx(0)
    assert m["AP_M"] == pytest.approx(100)


def test_more_than_100_objects_are_all_counted():
    boxes = [(x * 40, y * 40, 20, 20) for x in range(20) for y in range(15)]
    assert evaluate(make_gt(boxes), make_dets(boxes))["AP"] == pytest.approx(100)


def test_false_positive_in_ignored_region_is_free():
    real, false_positive = (10, 10, 20, 20), (600, 600, 20, 20)
    dets = make_dets([false_positive], 0.99) + make_dets([real], 0.5)
    assert evaluate(make_gt([real]), dets)["AP"] < 60
    ignored = make_gt([real], ignore=[(500, 500, 300, 300)])
    assert evaluate(ignored, dets)["AP"] == pytest.approx(100)


def test_convert_visdrone_lines(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    Image.new("RGB", (640, 480)).save(tmp_path / "images" / "a.jpg")
    (tmp_path / "annotations" / "a.txt").write_text(
        "10,20,30,40,1,4,0,0\n"      # car
        "0,0,100,100,0,0,0,0,\n"     # ignored region, trailing comma
        "5,5,10,10,1,11,0,0\n"       # "others"
        "\n")
    data = convert(tmp_path)
    assert (data["images"][0]["width"], data["images"][0]["height"]) == (640, 480)
    assert [a["bbox"] for a in data["annotations"]] == [[10, 20, 30, 40]]
    assert data["annotations"][0]["category_id"] == 4
    assert [r["bbox"] for r in data["ignore_regions"]] == [[0, 0, 100, 100]]

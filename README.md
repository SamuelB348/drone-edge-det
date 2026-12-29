# Small-object detection from drones on Jetson AGX Orin

**Question:** for the same energy per image, which change detects small objects
best (higher resolution, a P2 head, or distillation), and does the answer change
between FP16 and INT8?

Status: work in progress. No results yet.

## Layout

| Folder | Contents |
|---|---|
| `tools/` | Dataset conversion and evaluation (Python) |
| `tests/` | Python tests |
| `training/` | YOLOX fine-tuning, P2 head, distillation |
| `cpp/` | C++ inference: pre/post-processing, ONNX Runtime and TensorRT backends |
| `benchmarks/` | Latency, power and energy results |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Evaluate

```bash
python tools/visdrone_to_coco.py path/to/VisDrone2019-DET-val val.json
python tools/evaluate.py val.json detections.json
```

## Rules

- Calibrate INT8 on training images, tune on val, report on test-dev.
- Score every backend with `tools/evaluate.py`.
- Compare INT8 with FP16, in the same power mode.
- Never commit VisDrone images or trained weights to this repository.

## Results

All scores are on the VisDrone validation set (548 images), with a 640×640 input.

| Model | Trained on | AP | AP50 | AP_S | AP_M | AP_L |
|---|---|---:|---:|---:|---:|---:|
| YOLOX-S | COCO only | 5.19 | 8.87 | 1.64 | 8.31 | 30.66 |

<details>
<summary>AP per class</summary>

| Class | YOLOX-S (COCO only) |
|---|---:|
| pedestrian | 5.77 |
| people | – |
| bicycle | 1.11 |
| car | 26.54 |
| van | – |
| truck | 4.69 |
| tricycle | – |
| awning-tricycle | – |
| bus | 10.97 |
| motor | 2.87 |

– : no matching COCO class. These four count as 0 in the averages.

</details>

Up to 500 detections per image. AP_S: objects under 32×32 px in the original image.
Scored with `tools/evaluate.py`, which follows the VisDrone rules but isn't the official toolkit.

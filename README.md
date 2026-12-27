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

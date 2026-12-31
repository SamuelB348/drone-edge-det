# Small-object detection from drones

In aerial images, a lot of "objects" (humans, vehicles, etc.) appear small. The ability of AI models to correctly detect such small objects in such views is therefore very relevant to some applications (especially search and rescue, traffic monitoring, surveillance and defence). Detection models trained on COCO often struggle on this task because:
- the data they were trained on is taken from a third-person, eye-level perspective, where people or vehicles take up noticeable space in the picture
- the model architectures are designed to draw bounding boxes around relatively medium-sized objects

Possible solutions to work around this problem include fine-tuning the model on specific datasets (data change) or adding a fine-resolution head (model architecture change).

Another problem is that the applications where detecting small objects is useful are often embedded, and models have to be deployed on SWaP-constrained (size, weight and power) target devices, while staying performant on the detection task. This often requires the models to be quantized or optimized or pruned.

Given all these elements, I started with a YOLOX-S (Small) model that was pretrained on the COCO dataset and tried the following:
- fine-tuned it on VisDrone, a public dataset of drone images taken over streets and public spaces in China
- added a P2 detection head to see how it improves small-object detection
- quantised the model to INT8 to see if any accuracy improvement survives that quantisation

Without an embedded device, I couldn't test the actual energy and latency gains of quantisation, but still got useful results on detection accuracy.

## Dataset

[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) contains street scenes filmed by drones in China, at different heights, angles and times of day. Every person and vehicle is labelled with a bounding box and one of 10 classes.

| | Training | Validation |
|---|---:|---:|
| Images | 6,471 | 548 |
| Labelled objects | 343,204 | 38,759 |
| Objects per image, average | 53 | 71 |
| Objects per image, maximum | 902 | 317 |
| Small objects (area under 32×32 px) | 60.5% | 68.6% |
| Medium objects | 34.0% | 28.7% |
| Large objects (area of 96×96 px or more) | 5.5% | 2.8% |

Three things make it difficult:
- **The objects are tiny.** In the validation set, the median object is about 20 px wide and 25 px high. Once the image is resized to 640 px for the model, 44% of the objects are less than 8 px on their short side.
- **The scenes are crowded.** Objects often overlap or hide each other, and a single image can contain hundreds of them.
- **The classes are unbalanced.** Cars make up 42% of the training objects, and awning-tricycles less than 1%. Some classes are also very similar: "pedestrian" is a person standing or walking, while "people" covers those in any other position, such as sitting.

The annotations also mark "ignored regions", where objects are too small or too dense to be labelled one by one. Detections in those regions aren't counted in the scores.

I trained the model on the training set and measured all the scores below on the validation set.

## Model

YOLOX-S has three parts:
- **The backbone** extracts features from the image. Each level halves the resolution.
- **The neck** mixes the levels in both directions (top-down and bottom-up). "Merge" joins two levels, then applies a block of convolutions.
- **The head** predicts, for each grid cell, a box, a class and an objectness score.

![YOLOX-S: the neck uses levels P3 to P5 of the backbone](docs/images/yolox_s.svg)

The finest grid, P3, has 8-pixels wide cells, which is coarse for objects that are often smaller than that. The backbone already computes a finer level, P2, but the neck doesn't use it. I connected it and gave it its own head:

![YOLOX-S with a P2 head: the added parts are in orange](docs/images/yolox_s_p2.svg)

This adds a grid with 4-pixels wide cells, but the model needs 2.3 times more computation.

## Tools & Methods

**Inference.** The detection pipeline is written in C++17, with OpenCV for the images and ONNX Runtime to run the models. It covers everything around the model: resizing, decoding the output, non-maximum suppression (NMS) and conversion back to the original coordinates. the code is unit-tested with GoogleTest.

**Training.** The P2 head and the fine-tuning are in Python, with PyTorch and the original YOLOX code. Both models start from the COCO weights and were trained on a rented RTX 4090 with the same settings (50 epochs, batch size 8, 640×640 input), so that only the P2 head differs.

**Quantisation.** The models were converted to INT8 with NVIDIA's ModelOpt library, using 300 training images for calibration, and using the entropy method.

**Evaluation.** Every model is run through the C++ pipeline and scored by the same script. To check the C++ code, I compared it with a Python reference: the scores match to within 0.01 AP.

## Results

The first step was to fine-tune YOLOX (without the P2 head) on VisDrone, and check the difference with YOLOX trained only on COCO. Below is a comparison of the two models on a validation image from VisDrone, with a score threshold of 0.3.

| Before: trained on COCO only | After: fine-tuned on VisDrone |
|---|---|
| ![Few objects detected](docs/images/before.jpg) | ![Many more objects detected](docs/images/after.jpg) |

Note that COCO and Visdrone don't share exactly the same number or type of classes, the first has 80 classes while the latter has 10, and four VisDrone classes have no COCO equivalent (people, van, tricycle, awning-tricycle), so
they count as 0 for the COCO model.

The fair comparison is given int the table below :

VisDrone validation set (548 images), 640×640 input, FP32.

| Model | Trained on | AP | AP50 | AP_S | AP_M | AP_L |
|---|---|---:|---:|---:|---:|---:|
| YOLOX-S | COCO only | 5.19 | 8.87 | 1.64 | 8.31 | 30.66 |
| YOLOX-S | VisDrone, 50 epochs | 19.77 | 35.49 | 10.76 | 29.67 | **44.66** |

<"add a small analyze of this">

The next step was to add the P2 head and see if there was any gain for AP_S. Below is a comparison on a validation image of YOLOX-S and YOLOX-S + P2. In light blue, objects that only the P2 model found:

| Without P2 | With P2 |
|---|---|
| ![Correct detections without P2](docs/images/without_p2.jpg) | ![Correct detections with P2, with the new ones in light blue](docs/images/with_p2.jpg) |

*Over the whole image, YOLOX-S + P2 finds 44 of the 91
objects instead of 26, with 15 wrong detections in both cases. Only correct detections are
drawn. This is one of the images where P2 helps most, picked with `tools/find_examples.py`.*

AP_S covers objects under 32×32 px in the original image: 69% of the objects in this set.

| Model | Trained on | AP | AP50 | AP_S | AP_M | AP_L |
|---|---|---:|---:|---:|---:|---:|
| YOLOX-S | COCO only | 5.19 | 8.87 | 1.64 | 8.31 | 30.66 |
| YOLOX-S | VisDrone, 50 epochs | 19.77 | 35.49 | 10.76 | 29.67 | **44.66** |
| YOLOX-S + P2 | VisDrone, 50 epochs | **20.67** | **38.23** | **11.82** | **30.37** | 41.75 |
**The P2 head adds 1.06 points of AP_S (+10%), but costs 2.91 points on large objects.**
Both models were trained once, with the same settings, so part of these gaps may be due to
chance.


**The C++ pipeline matches a Python reference** to within 0.01 AP, on 500 COCO images and
on the 548 VisDrone images. Both are scored by the same script.

Scores come from `tools/evaluate.py`: up to 500 detections per image, and ignored regions
excluded. It follows the VisDrone rules but isn't the official toolkit.

### INT8 quantisation

**Most of P2's gain on small objects survives INT8:** +0.94 AP_S, against +1.06 in FP32.

The differences from FP32 are in brackets. The share counts the convolution operations. The
box branch is the part of the head that predicts the coordinates of the boxes.

**YOLOX-S**

| In INT8 | Share of the computation | AP | AP50 | AP_S | AP_M | AP_L |
|---|---:|---:|---:|---:|---:|---:|
| Nothing (FP32) | 0% | 19.77 | 35.49 | 10.76 | 29.67 | 44.66 |
| Everything | 100% | 18.68 (−1.09) | 34.56 (−0.92) | 9.98 (−0.77) | 28.26 (−1.41) | 44.10 (−0.57) |
| All but the box branch | 81% | 19.54 (−0.23) | 35.06 (−0.43) | 10.60 (−0.15) | 29.33 (−0.34) | 44.64 (−0.02) |
| **All but the last layer of the box branch** | **> 99.9%** | 19.45 (−0.32) | 35.04 (−0.45) | 10.59 (−0.16) | 29.21 (−0.46) | 45.77 (+1.11) |

**YOLOX-S + P2**

| In INT8 | Share of the computation | AP | AP50 | AP_S | AP_M | AP_L |
|---|---:|---:|---:|---:|---:|---:|
| Nothing (FP32) | 0% | 20.67 | 38.23 | 11.82 | 30.37 | 41.75 |
| Everything | 100% | 19.32 (−1.35) | 37.05 (−1.18) | 10.77 (−1.05) | 28.83 (−1.54) | 39.73 (−2.02) |
| All but the box branch | 66% | 20.27 (−0.40) | 37.68 (−0.54) | 11.53 (−0.29) | 29.90 (−0.47) | 41.55 (−0.20) |
| **All but the last layer of the box branch** | **> 99.9%** | 20.20 (−0.47) | 37.57 (−0.66) | 11.53 (−0.29) | 29.86 (−0.51) | 41.01 (−0.74) |

How I got there:

1. **Everything in INT8** cost 1.09 AP, and 1.35 with P2. In relative terms, AP fell about
   twice as much as AP50 (5.5% against 2.6% for YOLOX-S). AP50 accepts loosely placed boxes,
   so the objects were still found, but placed less precisely.
2. **Leaving the box branch in FP32**, to test that idea, recovered 79% of the lost AP, and
   70% with P2. But that branch is a large part of the computation: 19%, and 34% with P2.
3. **Leaving only its last layer in FP32**, the one that outputs the coordinates, recovers
   almost as much: 71%, and 65% with P2. More than 99.9% of the computation stays in INT8, so
   this is the version I kept.

Calibrated on 300 training images with ModelOpt's entropy method. The settings were compared
on the validation set, so the final scores may be slightly optimistic.

## What I found along the way

- **YOLOX silently drops objects in crowded images.** It keeps 120 objects per training
  image. With mosaic augmentation on VisDrone, that would have removed 32% of the objects
  (measured on 96 augmented images). The limit is raised to 1000 in
  `training/yolox_s_visdrone.py`.
- **At 640 px, 44% of the objects are under 8 px on their short side**, smaller than one
  cell of YOLOX's finest grid. That is the reason for testing a P2 head.
- **Most of the INT8 loss comes from the layers that output the box coordinates**, less than
  0.1% of the computation. The steps are in the INT8 section above.

## The P2 head

YOLOX predicts on three grids, with one cell every 8, 16 and 32 pixels. P2 adds a fourth,
with one cell every 4 pixels, for 34,000 predicted boxes instead of 8,400. The cost is 2.3
times more computation: 30.0 billion multiply-adds per image instead of 13.3.

- `training/p2_pafpn.py` extends YOLOX's neck with one more step in each direction. YOLOX's
  own code isn't modified.
- P2 comes last in the model's outputs. The other levels keep their numbers, so their
  pretrained weights still load.
- The C++ decoder recognises both kinds of model from the size of their output.

## How it works

```
image → letterbox → CHW float → model → decode → NMS → original coordinates
        └──── preprocess ────┘  backend  └────────── postprocess ─────────┘
```

Only the backend depends on the inference engine, ONNX Runtime. Everything else is
independent of it and unit-tested.

| Folder | Contents |
|---|---|
| `cpp/` | C++17 inference pipeline and its tests |
| `training/` | Data preparation, P2 head, YOLOX configurations, ONNX export |
| `quantization/` | INT8 quantisation with NVIDIA ModelOpt |
| `tools/` | Dataset conversion, evaluation, comparison with the Python reference |
| `tests/` | Python tests |

## Run the C++ detector

Tested on Ubuntu 22.04. Install the dependencies and ONNX Runtime 1.22:

```bash
sudo apt install build-essential cmake libopencv-dev libgtest-dev

mkdir -p ~/libs && cd ~/libs
wget https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz
tar xzf onnxruntime-linux-x64-1.22.0.tgz
# The package's CMake files point to two folders that don't exist
ln -s lib onnxruntime-linux-x64-1.22.0/lib64
ln -s . onnxruntime-linux-x64-1.22.0/include/onnxruntime
```

Then, from the root of this repository:

```bash
cmake -S cpp -B build -DCMAKE_PREFIX_PATH=$HOME/libs/onnxruntime-linux-x64-1.22.0
cmake --build build
ctest --test-dir build --output-on-failure

./build/detect model.onnx input.jpg output.jpg
```

To try it without training, use the COCO model published by YOLOX:
[yolox_s.onnx](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx).

## Reproduce the training

On an RTX 4090, about 2 hours for the baseline and 3 with P2, with PyTorch 2.8.0 and a
batch size of 8. YOLOX is used at commit `6ddff48`.

```bash
git clone https://github.com/Megvii-BaseDetection/YOLOX.git ../YOLOX
git -C ../YOLOX checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
pip install loguru tqdm thop tabulate psutil tensorboard ninja pycocotools \
    opencv-python-headless pillow onnx onnxruntime

python training/prepare_data.py
mkdir -p models
wget -P models https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth

export PYTHONPATH=$PWD/../YOLOX
python ../YOLOX/tools/train.py -f training/yolox_s_visdrone.py \
    -c models/yolox_s.pth -d 1 -b 8 --fp16
python training/export_onnx.py training/yolox_s_visdrone.py \
    outputs/yolox_s_visdrone/best_ckpt.pth models/yolox_s_visdrone.onnx
```

For the P2 model, replace `yolox_s_visdrone` with `yolox_s_p2_visdrone` in the last two
commands, and in the sections below.

## Reproduce the INT8 models

ModelOpt needs Python 3.11 or later and its own environment. This picks 300 training images,
then quantises the baseline:

```bash
python3.12 -m venv .venv-quant
.venv-quant/bin/pip install "nvidia-modelopt[onnx]==0.49.0" opencv-python-headless

python - <<'EOF'
import os, random, shutil
source = "data/VisDrone2019-DET-train/images"
random.seed(0)
os.makedirs("data/calib", exist_ok=True)
for name in random.sample(sorted(os.listdir(source)), 300):
    shutil.copy(f"{source}/{name}", "data/calib")
EOF

.venv-quant/bin/python quantization/quantize.py models/yolox_s_visdrone.onnx data/calib \
    models/yolox_s_visdrone_int8.onnx --method entropy --exclude '/head/reg_preds.*'
```

`--exclude` leaves the last layer of each box branch in FP32. The C++ programs run the INT8
models without any change.

## Reproduce the scores

```bash
pip install -r requirements.txt

IMAGES=data/VisDrone2019-DET-val/images
./build/evaluate_folder models/yolox_s_visdrone.onnx $IMAGES data/cpp.json
python tools/yolox_reference.py models/yolox_s_visdrone.onnx $IMAGES data/ref.json
python tools/compare_ap.py data/visdrone/annotations/val.json data/cpp.json data/ref.json
```

## Rules

- Calibrate INT8 on training images, never on validation images.
- Score every backend with the same script.
- Compare INT8 with FP32, for the same model and images.
- Don't commit the dataset or trained weights.

## Credits

- **Dataset:** [VisDrone](https://github.com/VisDrone/VisDrone-Dataset). Zhu et al.,
  *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI, 2021.
- **Model:** [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache 2.0). Ge et al.,
  *YOLOX: Exceeding YOLO Series in 2021*.

The code in this repository is under the Apache 2.0 licence.
# Small-object detection from drones on Jetson AGX Orin

**Question:** for the same energy per image, which change detects small objects
best (higher resolution, a P2 head, or distillation), and does the answer change
between FP16 and INT8?

**Status:** work in progress. YOLOX-S is trained on VisDrone and runs in C++ with ONNX
Runtime. Next: a P2 detection head, then TensorRT and energy measurements on the Jetson.

| Before: trained on COCO only | After: fine-tuned on VisDrone |
|---|---|
| ![Few objects detected](docs/images/before.jpg) | ![Many more objects detected](docs/images/after.jpg) |

*YOLOX-S in C++, score above 0.3. This image was selected because the difference is
large; the table below gives the fair comparison. Image: VisDrone2019-DET, validation set.*

## Results

VisDrone validation set (548 images), 640×640 input, FP32.

"insert table"

AP_S covers objects under 32×32 px in the original image: 69% of the objects in this set.
Four VisDrone classes have no COCO equivalent (people, van, tricycle, awning-tricycle), so
they count as 0 for the COCO model.

**The C++ pipeline matches a Python reference** to within 0.01 AP, on 500 COCO images and
on the 548 VisDrone images. Both are scored by the same script.

Scores come from `tools/evaluate.py`: up to 500 detections per image, and ignored regions
excluded. It follows the VisDrone rules but isn't the official toolkit.

## What I found along the way

- **YOLOX silently drops objects in crowded images.** It keeps 120 objects per training
  image. With mosaic augmentation on VisDrone, that would have removed 32% of the objects
  (measured on 96 augmented images). The limit is raised to 1000 in
  `training/yolox_s_visdrone.py`.
- **At 640 px, 44% of the objects are under 8 px on their short side**, smaller than one
  cell of YOLOX's finest grid. That is the reason for testing a P2 head and higher
  resolutions.

## How it works

```
image → letterbox → CHW float → model → decode → NMS → original coordinates
        └──── preprocess ────┘  backend  └────────── postprocess ─────────┘
```

Only the backend depends on the inference engine: ONNX Runtime today, TensorRT next.
Everything else is shared and unit-tested.

| Folder | Contents |
|---|---|
| `cpp/` | C++17 inference pipeline and its tests |
| `training/` | Data preparation, YOLOX configuration, ONNX export |
| `tools/` | Dataset conversion, evaluation, comparison with the Python reference |
| `tests/` | Python tests |
| `benchmarks/` | Latency, power and energy results (to come) |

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

About 2 hours on an RTX 4090, with PyTorch 2.8.0 and a batch size of 8. YOLOX is used at
commit `6ddff48`.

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

## Reproduce the scores

```bash
pip install -r requirements.txt

IMAGES=data/VisDrone2019-DET-val/images
./build/evaluate_folder models/yolox_s_visdrone.onnx $IMAGES data/cpp.json
python tools/yolox_reference.py models/yolox_s_visdrone.onnx $IMAGES data/ref.json
python tools/compare_ap.py data/visdrone/annotations/val.json data/cpp.json data/ref.json
```

## Rules

- Calibrate INT8 on training images, tune on val, report on test-dev.
- Score every backend with the same script.
- Compare INT8 with FP16, in the same power mode.
- Don't commit the dataset or trained weights.

## Credits

- **Dataset:** [VisDrone](https://github.com/VisDrone/VisDrone-Dataset). Zhu et al.,
  *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI, 2021.
- **Model:** [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache 2.0). Ge et al.,
  *YOLOX: Exceeding YOLO Series in 2021*.

The code in this repository is under the Apache 2.0 licence.
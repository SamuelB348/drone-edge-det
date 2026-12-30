"""Quantise an ONNX model to INT8 with NVIDIA ModelOpt.

Usage:
    python quantization/quantize.py MODEL.onnx CALIBRATION_FOLDER OUTPUT.onnx --method entropy
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from modelopt.onnx.quantization import quantize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from yolox_reference import preprocess


def load_calibration_images(folder, size):
    """Return the preprocessed images as one (N, 3, size, size) array."""
    images = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            image = cv2.imread(str(path))
            tensor, _ = preprocess(image, size)
            images.append(tensor)
    return np.concatenate(images, axis=0)


def read_input_size(model_path):
    """Return the input size of a model whose input is (1, 3, size, size)."""
    model = onnx.load(model_path)
    return model.graph.input[0].type.tensor_type.shape.dim[3].dim_value


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="FP32 ONNX model")
    parser.add_argument("images", help="folder of calibration images, from the training set")
    parser.add_argument("output", help="where to save the INT8 model")
    parser.add_argument("--method", choices=["max", "entropy"], default="entropy")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="names of the nodes to leave unquantised")
    args = parser.parse_args()

    size = read_input_size(args.model)
    images = load_calibration_images(args.images, size)
    print(f"{len(images)} calibration images, {size}x{size}")

    quantize(
        onnx_path=args.model,
        quantize_mode="int8",
        calibration_data=images,
        calibration_method=args.method,
        calibration_eps=["cpu"],
        # The default is FP16, which is very slow on a CPU
        high_precision_dtype="fp32",
        nodes_to_exclude=args.exclude,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
"""Export a trained YOLOX model to ONNX, and check that it gives the same output.

Replaces YOLOX's tools/export_onnx.py, which fails with recent PyTorch versions.
The model keeps YOLOX's raw output: boxes are decoded in C++.

Usage, from the YOLOX folder:
    PYTHONPATH=. python <repo>/training/export_onnx.py \
        <repo>/training/yolox_s_visdrone.py best_ckpt.pth yolox_s_visdrone.onnx
"""
import argparse

import numpy as np
import onnxruntime
import torch
from torch import nn
from yolox.exp import get_exp
from yolox.models.network_blocks import SiLU
from yolox.utils import replace_module


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()

    exp = get_exp(args.config, None)
    model = exp.get_model()
    # Our own checkpoint, so loading the NumPy number YOLOX stores in it is safe
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model = replace_module(model, nn.SiLU, SiLU)   # written with basic operations
    model.head.decode_in_inference = False

    image = torch.rand(1, 3, *exp.test_size) * 255
    with torch.no_grad():
        expected = model(image).numpy()
        torch.onnx.export(model, image, args.output, input_names=["images"],
                          output_names=["output"], opset_version=17, dynamo=False)

    session = onnxruntime.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    result = session.run(None, {"images": image.numpy()})[0]
    difference = np.abs(result - expected).max()
    print(f"{args.output}: input {tuple(image.shape)}, output {result.shape}, "
          f"largest difference with PyTorch {difference:.6f}")
    if difference > 1e-2:
        raise SystemExit("The exported model doesn't match PyTorch")


if __name__ == "__main__":
    main()

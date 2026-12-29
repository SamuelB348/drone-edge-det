"""YOLOX-S fine-tuned on VisDrone at 640 px: the baseline, without P2.

Usage, from the YOLOX folder:
    python tools/train.py -f <repo>/training/yolox_s_visdrone.py \
        -c <repo>/models/yolox_s.pth -d 1 -b 8 --fp16
"""
import os
from pathlib import Path

from yolox.exp import Exp as BaseExp

REPO = Path(__file__).resolve().parents[1]

# YOLOX saves the best AP as a NumPy number, which recent PyTorch versions refuse
# to load by default, so --resume would fail. Only load checkpoints you trust.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


class Exp(BaseExp):
    def __init__(self):
        super().__init__()

        # Model: these two values make it the "S" size
        self.depth = 0.33
        self.width = 0.50
        self.num_classes = 10

        # Data, prepared by training/prepare_data.py
        self.data_dir = str(REPO / "data" / "visdrone")
        self.train_ann = "train.json"
        self.val_ann = "val.json"
        # YOLOX keeps 120 objects per training image and silently drops the rest.
        # One VisDrone image can hold 902, and mosaic combines four images.
        self.max_labels = 1000

        # Schedule: the P2 version must use exactly the same
        self.max_epoch = 50
        self.warmup_epochs = 2
        self.no_aug_epochs = 10
        self.eval_interval = 5

        # Checkpoints: set OUTPUT_DIR to a Google Drive folder on Colab
        self.output_dir = os.environ.get("OUTPUT_DIR", str(REPO / "outputs"))
        self.exp_name = "yolox_s_visdrone"
        self.save_history_ckpt = False   # keep only the latest and the best

    def get_data_loader(self, *args, **kwargs):
        loader = super().get_data_loader(*args, **kwargs)
        # The limit is hard-coded in YOLOX, so change it once the dataset exists
        loader.dataset.preproc.max_labels = self.max_labels
        return loader
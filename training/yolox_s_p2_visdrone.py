from yolox_s_visdrone import Exp as BaselineExp
import torch.nn as nn


class Exp(BaselineExp):
    def __init__(self):
        super().__init__()
        self.exp_name = "yolox_s_p2_visdrone"

    def get_model(self):
        from yolox.models import YOLOX, YOLOXHead
        from p2_pafpn import P2PAFPN

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03

        if getattr(self, "model", None) is None:
            in_channels = [256, 512, 1024, 128]
            backbone = P2PAFPN(self.depth, self.width, act=self.act)
            head = YOLOXHead(
                self.num_classes, 
                self.width, 
                strides=[8, 16, 32, 4], 
                in_channels=in_channels, 
                act=self.act
                )
            self.model = YOLOX(backbone, head)

        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        self.model.train()
        return self.model

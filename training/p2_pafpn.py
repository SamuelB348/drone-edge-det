import torch
from yolox.models.network_blocks import BaseConv, CSPLayer, DWConv
from yolox.models.yolo_pafpn import YOLOPAFPN


class P2PAFPN(YOLOPAFPN):
    """
    YOLOPAFPN with an additional P2 path, for small objects.
    """

    def __init__(self, depth=1.0, width=1.0, depthwise=False, act="silu"):
        super().__init__(depth, width, depthwise=depthwise, act=act)
        self.backbone.out_features = ("dark2", "dark3", "dark4", "dark5")

        Conv = DWConv if depthwise else BaseConv
        p2_channels = int(128 * width)
        p3_channels = int(256 * width)
        num_blocks = round(3 * depth)

        # top-down, P3 -> P2
        self.reduce_conv2 = BaseConv(p3_channels, p2_channels, 1, 1, act=act)
        self.C3_p2 = CSPLayer(
            2 * p2_channels, p2_channels, num_blocks, False, depthwise=depthwise, act=act
        )

        # bottom-up, P2 -> P3
        self.bu_conv3 = Conv(p2_channels, p2_channels, 3, 2, act=act)
        self.C3_n2 = CSPLayer(
            2 * p2_channels, p3_channels, num_blocks, False, depthwise=depthwise, act=act
        )

    def forward(self, input):
        # The comments give channels/stride for YOLOX-S (width 0.50)
        features = self.backbone(input)
        x3 = features["dark2"]  # 64/4
        x2 = features["dark3"]  # 128/8
        x1 = features["dark4"]  # 256/16
        x0 = features["dark5"]  # 512/32

        # top-down
        fpn_out0 = self.lateral_conv0(x0)  # 512->256/32
        f_out0 = self.upsample(fpn_out0)  # 256/16
        f_out0 = torch.cat([f_out0, x1], 1)  # 256->512/16
        f_out0 = self.C3_p4(f_out0)  # 512->256/16

        fpn_out1 = self.reduce_conv1(f_out0)  # 256->128/16
        f_out1 = self.upsample(fpn_out1)  # 128/8
        f_out1 = torch.cat([f_out1, x2], 1)  # 128->256/8
        f_out1 = self.C3_p3(f_out1)  # 256->128/8

        fpn_out2 = self.reduce_conv2(f_out1)  # 128->64/8
        f_out2 = self.upsample(fpn_out2)  # 64/4
        f_out2 = torch.cat([f_out2, x3], 1)  # 64->128/4
        pan_out3 = self.C3_p2(f_out2)  # 128->64/4

        # bottom-up
        p_out2 = self.bu_conv3(pan_out3)  # 64->64/8
        p_out2 = torch.cat([p_out2, fpn_out2], 1)  # 64->128/8
        pan_out2 = self.C3_n2(p_out2)  # 128->128/8

        p_out1 = self.bu_conv2(pan_out2)  # 128->128/16
        p_out1 = torch.cat([p_out1, fpn_out1], 1)  # 128->256/16
        pan_out1 = self.C3_n3(p_out1)  # 256->256/16

        p_out0 = self.bu_conv1(pan_out1)  # 256->256/32
        p_out0 = torch.cat([p_out0, fpn_out0], 1)  # 256->512/32
        pan_out0 = self.C3_n4(p_out0)  # 512->512/32

        return pan_out2, pan_out1, pan_out0, pan_out3

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.resnet_backbone import ResNet50Backbone
from models.mscf import MSCF
from models.efr import EFR


class IndiSegNet(nn.Module):

    def __init__(self, num_classes=26, pretrained=False):
        super().__init__()

        # 1. ResNet50 feature extraction
        self.backbone = ResNet50Backbone(
            pretrained=pretrained
        )

        # 2. Multi-Scale Contextual Features Capturing
        self.mscf1 = MSCF(64 + 256)
        self.mscf2 = MSCF(256 + 512)
        self.mscf3 = MSCF(512 + 1024)

        self.mscf4 = MSCF(64 + 64)
        self.mscf5 = MSCF(64 + 64)
        self.mscf6 = MSCF(64 + 64)

        # 3. Encoded Features Refining
        self.efr1 = EFR(64 + 64)
        self.efr2 = EFR(64 + 64)
        self.efr3 = EFR(64 + 64)

        # 4. Final segmentation classifier
        self.classifier = nn.Conv2d(
            64,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):

        # Backbone features
        f1, f2, f3, f4 = self.backbone(x)

        # Upsample all four backbone features by 2
        f1_up = F.interpolate(
            f1, scale_factor=2,
            mode="bilinear", align_corners=False
        )

        f2_up = F.interpolate(
            f2, scale_factor=2,
            mode="bilinear", align_corners=False
        )

        f3_up = F.interpolate(
            f3, scale_factor=2,
            mode="bilinear", align_corners=False
        )

        f4_up = F.interpolate(
            f4, scale_factor=2,
            mode="bilinear", align_corners=False
        )

        # MSCF stage 1
        e1 = self.mscf1(f1_up, f2_up)
        e2 = self.mscf2(f2_up, f3_up)
        e3 = self.mscf3(f3_up, f4_up)

        # MSCF stage 2
        e4 = self.mscf4(e1, e2)
        e5 = self.mscf5(e2, e3)
        e6 = self.mscf6(e4, e5)

        # EFR stage
        d1 = self.efr1(e6, e4)
        d2 = self.efr2(d1, e1)
        d3 = self.efr3(d2, f1_up)

        # Final class-wise segmentation logits
        output = self.classifier(d3)

        return output

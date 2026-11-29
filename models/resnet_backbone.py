
import torch
import torch.nn as nn
from torchvision import models


class ResNet50Backbone(nn.Module):

    def __init__(self, pretrained=False):
        super().__init__()

        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained else None
        )

        backbone = models.resnet50(weights=weights)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu
        )

        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

    def forward(self, x):

        f1 = self.stem(x)

        x = self.maxpool(f1)

        f2 = self.layer1(x)
        f3 = self.layer2(f2)
        f4 = self.layer3(f3)

        return f1, f2, f3, f4

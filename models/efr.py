
import torch
import torch.nn as nn
import torch.nn.functional as F


class EFR(nn.Module):
    """
    Encoded Features Refining block.
    Upsamples the lower-resolution feature,
    concatenates it with the higher-resolution feature,
    and applies two 3x3 convolutions.
    """

    def __init__(self, in_channels, out_channels=64):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, low, high):

        low = F.interpolate(
            low,
            size=high.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([low, high], dim=1)

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))

        return x


class EFRWeightedFusion(nn.Module):
    """
    Weighted fusion of refined EFR feature maps.
    Learnable normalized weights are an implementation
    choice because the paper does not specify how weights
    are obtained.
    """

    def __init__(self, num_features=3):
        super().__init__()

        self.weights = nn.Parameter(
            torch.ones(num_features)
        )

    def forward(self, features):

        if len(features) != len(self.weights):
            raise ValueError(
                "Number of feature maps must match fusion weights."
            )

        target_size = features[0].shape[-2:]

        for feature in features:
            if feature.shape[1] != features[0].shape[1]:
                raise ValueError(
                    "All feature maps must have the same channels."
                )

            if feature.shape[-2:] != target_size:
                raise ValueError(
                    "All feature maps must have the same spatial size."
                )

        weights = torch.softmax(self.weights, dim=0)

        output = sum(
            weights[i] * features[i]
            for i in range(len(features))
        )

        return output

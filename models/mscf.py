
import torch
import torch.nn as nn


class MSCF(nn.Module):

    def __init__(self, in_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, 64,
            kernel_size=3, padding=1
        )

        self.conv2 = nn.Conv2d(
            64, 64,
            kernel_size=3, padding=1
        )

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AvgPool2d(2)

    def forward(self, high, low):

        high = self.pool(high)

        combined = torch.cat(
            [high, low], dim=1
        )

        x = self.relu(self.conv1(combined))
        x = self.relu(self.conv2(x))

        return x

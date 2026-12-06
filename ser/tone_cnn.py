"""AudioSet convolutional features adapted to the project's 64-band Log-Mel."""
import torch
from torch import nn
from torch.nn import functional as F


class AcousticBlock(nn.Module):
    def __init__(self, inputs, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        return F.avg_pool2d(F.relu(self.bn2(self.conv2(x))), 2)


class ToneCNN(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.conv_block1 = AcousticBlock(1, 64)
        self.conv_block2 = AcousticBlock(64, 128)
        self.conv_block3 = AcousticBlock(128, 256)
        self.conv_block4 = AcousticBlock(256, 512)
        self.head = nn.Sequential(nn.LayerNorm(3072), nn.Linear(3072, 256),
                                  nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 6))

    def encode(self, x):
        # Pretrained filters expect time first. Two adjacent frames form one time step.
        x = F.avg_pool2d(x.transpose(2, 3), (2, 1))
        return self.conv_block3(self.conv_block2(self.conv_block1(x)))

    @staticmethod
    def statistics(x):
        # Keep two frequency regions and pool over time and frequencies within each region.
        x = x.float().transpose(2, 3).reshape(x.size(0), x.size(1), 2, -1)
        variance, mean = torch.var_mean(x, dim=3, unbiased=False)
        return torch.cat((mean, (variance + 1e-5).sqrt()), dim=2).flatten(1)

    def classify(self, encoded):
        high = self.conv_block4(encoded)
        features = torch.cat((self.statistics(encoded), self.statistics(high)), dim=1)
        return self.head(features)

    def forward(self, x):
        return self.classify(self.encode(x))

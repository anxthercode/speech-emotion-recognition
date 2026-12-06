"""CNNs producing six logits from a window of Log-Mel features."""
import torch
from torch import nn


class EmotionCNN(nn.Module):
    def __init__(self, dropout=.2, architecture="baseline"):
        super().__init__()
        self.architecture = architecture
        if architecture == "frequency_stats":
            # A strided first convolution keeps enough Mel resolution for four bands.
            self.features = nn.Sequential(
                nn.Conv2d(1, 24, 5, stride=(1, 2), padding=2, bias=False),
                nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(24, 48, 3, padding=1, bias=False),
                nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(48, 96, 3, padding=1, bias=False),
                nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2),
            )
            self.head = nn.Sequential(nn.Linear(96 * 4 * 2, 128), nn.LayerNorm(128),
                                      nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 6))
            return
        if architecture != "baseline":
            raise ValueError(f"Unknown CNN architecture: {architecture}")
        layers = []
        previous = 1
        for channels in (32, 64, 128):
            layers.extend([nn.Conv2d(previous, channels, 3, padding=1), nn.BatchNorm2d(channels),
                           nn.ReLU(), nn.MaxPool2d(2)])
            previous = channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 6))

    def forward(self, x):
        features = self.features(x)
        if self.architecture == "frequency_stats":
            bands = features.float().reshape(features.size(0), features.size(1), 4, -1)
            mean = bands.mean(dim=3)
            deviation = (bands.var(dim=3, unbiased=False) + 1e-5).sqrt()
            return self.head(torch.cat((mean, deviation), dim=2).flatten(1))
        return self.head(self.pool(features))

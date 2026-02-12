import torch.nn as nn

class DetectionHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return self.net(x)

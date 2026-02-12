import torch
import torch.nn as nn
import timm

class Backbone(nn.Module):
    def __init__(self, name: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        # features_only=True returns a list of feature maps from different stages
        # out_indices=(4,) selects the last feature map (stride 32 usually)
        self.model = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(4,))

        # Determine output channels by running a dummy forward pass
        dummy = torch.randn(1, 3, 224, 224)
        features = self.model(dummy)
        self.out_channels = features[-1].shape[1]
        self.out_stride = 32

    def forward(self, x):
        features = self.model(x)
        return features[-1]

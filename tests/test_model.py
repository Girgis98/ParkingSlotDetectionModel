import pytest
import torch
from src.models.components.backbone import Backbone
from src.models.components.head import DetectionHead
from src.models.module import ParkingModule
from src.models.components.loss import ParkingLoss

def test_backbone():
    backbone = Backbone(name="efficientnet_b0")
    dummy = torch.randn(1, 3, 512, 512)
    out = backbone(dummy)
    assert out.shape == (1, 320, 16, 16)

def test_head():
    head = DetectionHead(320, 6)
    dummy = torch.randn(1, 320, 16, 16)
    out = head(dummy)
    assert out.shape == (1, 6, 16, 16)

def test_module():
    backbone = Backbone(name="efficientnet_b0")
    head = DetectionHead(320, 6)
    loss = ParkingLoss()
    module = ParkingModule(backbone, head, loss)

    dummy = torch.randn(2, 3, 512, 512)
    out = module(dummy)
    assert out.shape == (2, 6, 16, 16)

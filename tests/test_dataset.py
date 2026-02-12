import pytest
import os
import torch
from src.data.dataset import ParkingSlotDataset

@pytest.fixture
def dataset_path():
    # Make sure we use the generated data
    path = "data/raw/train"
    if not os.path.exists(path):
        pytest.skip("Data not found")
    return path

def test_dataset_len(dataset_path):
    dataset = ParkingSlotDataset(dataset_path)
    assert len(dataset) > 0

def test_dataset_getitem(dataset_path):
    dataset = ParkingSlotDataset(dataset_path)
    image, target = dataset[0]
    # Default transform converts to tensor
    assert image.shape == (3, 512, 512)
    assert target.shape == (6, 16, 16)
    assert image.dtype == torch.float32
    assert target.dtype == torch.float32

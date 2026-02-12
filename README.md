# Modernized Parking Slot Detection

This repository contains a modernized implementation of a parking slot detection model, refactored from a legacy Jupyter notebook.

## Features

- **Production-Grade Structure**: Organized into `src`, `configs`, `tests`.
- **PyTorch Lightning**: Modular training loop with callbacks and logging.
- **Hydra Configuration**: Flexible and reproducible configuration management.
- **Modern Backbones**: Integration with `timm` for easy switching of backbones (e.g., EfficientNet, ConvNeXt).
- **Unified Logging**: Abstraction for WandB, Comet, and TensorBoard.
- **Testing**: Unit tests for data and model components.

## Installation

Dependencies are managed via `pyproject.toml`.

```bash
pip install -e .
```

## Usage

### Training

To train the model using the default configuration:

```bash
python src/train.py
```

### Configuration

The project uses [Hydra](https://hydra.cc/) for configuration. You can override parameters from the command line.

**Change Backbone:**
```bash
python src/train.py model.backbone.name=convnext_tiny model.head.in_channels=768
```

**Change Batch Size:**
```bash
python src/train.py data.batch_size=16
```

**Enable WandB Logging:**
```bash
python src/train.py logger.wandb.enabled=True logger.wandb.project=my-project
```

### Data Generation

If you don't have the original dataset, you can generate synthetic data for testing purposes:

```bash
python scripts/generate_dummy_data.py
```

## Project Structure

- `src/data`: Dataset (`ParkingSlotDataset`) and LightningDataModule (`ParkingDataModule`).
- `src/models`: LightningModule (`ParkingModule`) and components (`Backbone`, `DetectionHead`, `ParkingLoss`).
- `src/training`: (Placeholder for advanced training loops if needed).
- `src/evaluation`: Metrics implementation (`ParkingMetrics`).
- `src/utils`: Logging abstraction (`UnifiedLogger`).
- `configs`: YAML configuration files.
- `scripts`: Helper scripts.
- `tests`: Unit tests.

# Migration Summary

## What was Wrong
- **Monolithic Notebook**: All logic (data loading, model, training, evaluation) was in a single, hard-to-maintain notebook (`ParkingDetectionModel.ipynb`).
- **Hardcoded Paths**: Logic depended on specific Google Drive paths (e.g., `/content/drive/MyDrive/train_aug_all`).
- **Legacy Components**: Custom ConvNet backbone was outdated and implemented manually without using modern libraries.
- **Manual Training Loop**: The training loop was manual, making it difficult to extend, with no automatic checkpointing or robust logging abstraction.
- **Unclear Metrics**: Evaluation logic was intertwined with training loops and hard to verify or reuse.
- **No Dependency Management**: Dependencies were installed via `!pip install` cells in the notebook.

## What was Fixed
- **Refactoring**: Split code into modular components (`src/data`, `src/models`, `src/evaluation`, `src/utils`).
- **Configuration**: Introduced [Hydra](https://hydra.cc/) to manage hyperparameters and paths via structured YAML files in `configs/`.
- **Backbone**: Switched to `timm` (PyTorch Image Models) for access to state-of-the-art pretrained backbones (default: EfficientNet-B0).
- **Framework**: Migrated to **PyTorch Lightning** for standardized training, validation, and testing loops, automatic checkpointing, and mixed precision support.
- **Logging**: Implemented `UnifiedLogger` to support multiple trackers (WandB, Comet, TensorBoard) via configuration.
- **Testing**: Added unit tests using `pytest` for dataset and model components to ensure reliability.
- **Reproducibility**: Added seed setting and centralized configuration.

## Assumptions & Changes
- **Data Format**: Assumed the original data format based on the notebook analysis (images + JSON annotations). Implemented `ParkingSlotDataset` to handle this format and generate the required `(6, 16, 16)` target tensor used by the original logic.
- **Loss Function**: Re-implemented the specific regression/confidence loss from the notebook logic but vectorized it for better performance and readability.
- **Metrics**: Implemented `ParkingMetrics` to calculate accuracy, precision, recall, and F1 based on the complex thresholding logic described in the legacy code (matching coordinates, direction, and shape).

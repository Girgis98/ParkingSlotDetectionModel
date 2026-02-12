from typing import Any

import torch
from pytorch_lightning import LightningModule
from torchmetrics import MeanMetric

from src.evaluation.metrics import ParkingMetrics

class ParkingModule(LightningModule):
    def __init__(
        self,
        backbone: torch.nn.Module,
        head: torch.nn.Module,
        loss: torch.nn.Module,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0005,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["backbone", "head", "loss"])

        self.backbone = backbone
        self.head = head
        self.loss = loss

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.train_metrics = ParkingMetrics()
        self.val_metrics = ParkingMetrics()
        self.test_metrics = ParkingMetrics()

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        return self.head(features)

    def on_train_start(self):
        self.val_loss.reset()
        self.val_metrics.reset()

    def training_step(self, batch: Any, batch_idx: int):
        x, y = batch
        preds = self.forward(x)
        loss = self.loss(preds, y)

        self.train_loss(loss)
        self.train_metrics(preds, y)

        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        # Note: calling compute() on metrics every step might be expensive if distributed,
        # but torchmetrics handles caching. on_step=False means it computes at epoch end.
        # But logging requires a value.
        # Actually, self.log with on_epoch=True handles metric accumulation automatically if passing the metric object?
        # No, for custom metrics, we should pass the metric object or compute result.
        # Ideally: self.log_dict(self.train_metrics, on_step=False, on_epoch=True) works if metric returns dict?
        # ParkingMetrics returns dict. PL might support it.
        # If not, we iterate.
        # To be safe:
        # We don't log metrics here manually if we want efficient accumulation.
        # But we want to see them in progress bar?
        # Let's just log at epoch end.
        return loss

    def on_train_epoch_end(self):
        metrics = self.train_metrics.compute()
        self.log_dict({f"train/{k}": v for k, v in metrics.items()}, on_epoch=True, prog_bar=True)
        self.train_metrics.reset()

    def validation_step(self, batch: Any, batch_idx: int):
        x, y = batch
        preds = self.forward(x)
        loss = self.loss(preds, y)

        self.val_loss(loss)
        self.val_metrics(preds, y)

        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self):
        metrics = self.val_metrics.compute()
        self.log_dict({f"val/{k}": v for k, v in metrics.items()}, on_epoch=True, prog_bar=True)
        self.val_metrics.reset()

    def test_step(self, batch: Any, batch_idx: int):
        x, y = batch
        preds = self.forward(x)
        loss = self.loss(preds, y)

        self.test_loss(loss)
        self.test_metrics(preds, y)

        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self):
        metrics = self.test_metrics.compute()
        self.log_dict({f"test/{k}": v for k, v in metrics.items()}, on_epoch=True, prog_bar=True)
        self.test_metrics.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            params=self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        return {"optimizer": optimizer}

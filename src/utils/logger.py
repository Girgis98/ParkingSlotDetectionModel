from typing import List, Dict
from pytorch_lightning.loggers import Logger, WandbLogger, CometLogger, TensorBoardLogger
from omegaconf import DictConfig

class UnifiedLogger:
    def __init__(self, config: DictConfig):
        self.config = config

    def make_loggers(self) -> List[Logger]:
        loggers = []
        cfg = self.config

        if cfg.get("wandb", {}).get("enabled"):
            try:
                # We assume wandb is installed
                import wandb
                wandb_logger = WandbLogger(
                    project=cfg.wandb.project,
                    entity=cfg.wandb.entity,
                    offline=True # Default to offline for safety in this env
                )
                loggers.append(wandb_logger)
            except ImportError:
                print("Wandb not installed, skipping.")

        if cfg.get("comet", {}).get("enabled"):
            try:
                import comet_ml
                comet_logger = CometLogger(
                    project_name=cfg.comet.project_name,
                    offline=True
                )
                loggers.append(comet_logger)
            except ImportError:
                print("Comet not installed, skipping.")

        if not loggers:
            # Default to TensorBoard
            loggers.append(TensorBoardLogger(save_dir=cfg.get("save_dir", "logs/"), name="default"))

        return loggers

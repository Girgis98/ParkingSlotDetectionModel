import hydra
from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning import seed_everything

from src.utils.logger import UnifiedLogger

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def train(cfg: DictConfig):
    # Set seed
    if cfg.get("seed"):
        seed_everything(cfg.seed, workers=True)

    # Init DataModule
    print(f"Instantiating DataModule <{cfg.data._target_}>")
    datamodule = hydra.utils.instantiate(cfg.data)

    # Init Model
    print(f"Instantiating Model <{cfg.model._target_}>")
    model = hydra.utils.instantiate(cfg.model)

    # Init Loggers
    logger_factory = UnifiedLogger(cfg.logger)
    loggers = logger_factory.make_loggers()

    # Init Trainer
    print(f"Instantiating Trainer <{cfg.trainer._target_}>")
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        logger=loggers,
    )

    # Train
    print("Starting training!")
    trainer.fit(model=model, datamodule=datamodule)

    # Test
    print("Starting testing!")
    trainer.test(model=model, datamodule=datamodule)

if __name__ == "__main__":
    train()

import pytorch_lightning as pl
from config import seed, WanDBConfig, CallbackConfig
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

def seed_everything(seed: int) -> None:
    deterministic = True if seed else False
    if deterministic:
        pl.seed_everything(seed=seed, workers=True)
    return deterministic

def main():
    seed_everything(seed=seed)
    wandb_config = WanDBConfig(name="test-run")
    wandb_logger = WandbLogger(
        project=wandb_config.project,
        entity=wandb_config.entity,
        name=wandb_config.name,
        log_model=wandb_config.log_model,
    )

    callback_config = CallbackConfig()
    callback = ModelCheckpoint(
        save_top_k=callback_config.n_checkpoints_to_save,
        mode=callback_config.metric_mode,
        save_last=callback_config.save_last,
        save_on_exception=callback_config.save_on_exception,
        auto_insert_metric_name=callback_config.auto_insert_metric_name,
        save_weights_only=callback_config.save_weights_only,
        save_on_train_epoch_end=callback_config.save_on_train_epoch_end,
        every_n_epochs=callback_config.every_n_epochs,
    )

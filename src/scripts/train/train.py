import pandas as pd
from sklearn.model_selection import KFold

import torch
import pytorch_lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from config import seed, WanDBConfig, CallbackConfig
from src.datasets.biomass_dataset import BiomassDataset

MODEL_PATH = ""
MODEL_NAME = ""
DATASET_PATH = ""
IMG_BASE_PATH = ""
METADATA_COLS = []

def seed_everything(seed: int) -> None:
    deterministic = True if seed else False
    if deterministic:
        pl.seed_everything(seed=seed, workers=True)
    return deterministic

def create_dataset():
    df = pd.read_csv(DATASET_PATH)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    result = next(kf.split(df), None)
    train = df.iloc[result[0]]
    train_dataset = BiomassDataset(train, IMG_BASE_PATH, METADATA_COLS)
    val = df.iloc[result[1]]
    val_dataset = BiomassDataset(val, IMG_BASE_PATH, METADATA_COLS, train=False)
    return train_dataset, val_dataset

def main():
    seed_everything(seed=seed)
    train_dataset, val_dataset = create_dataset()
    model_dinov2 = torch.hub.load(MODEL_PATH, MODEL_NAME)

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

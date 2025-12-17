import os

import wandb
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchmetrics import MetricCollection
import pytorch_lightning as pl
import lightning
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from config import seed, WanDBConfig, CallbackConfig
from src.datasets.biomass_dataset import BiomassDataset
from src.trainers.lit_trainer import LitRegressionTrainer
from src.metrics.regression_metrics import KEY2REGRESSION_METRICS
from src.models.dino_backbone import DinoBackbone, get_backbone_out_dims
from src.models.regression_head import MasModel
from src.models.regression_forward import RegressionForward

MODEL_PATH = "facebook/dinov2-base"
MODEL_CACHE_DIR = "./dinov2-base"
MODEL_NAME = ""
DATASET_PATH = "/kaggle/input/csiro-biomass/train.csv"
IMG_BASE_PATH = "/kaggle/input/csiro-biomass/"
METADATA_COLS = [
    "image_path",
    "Sampling_Date",
    "State",
    "Species",
    "Pre_GSHH_NDVI",
    "Height_Ave_cm",
]
TARGET_NAMES = [
    "Dry_Clover_g",
    "Dry_Dead_g",
    "Dry_Green_g",
    "Dry_Total_g",
    "GDM_g"
]
USE_K_FOLD = False
BATCH_SIZE = 2
N_EPOCHS = 10


def seed_everything(seed: int) -> None:
    deterministic = True if seed else False
    if deterministic:
        pl.seed_everything(seed=seed, workers=True)
    return deterministic

def prepare_df(df, meta_cols):
    meta_df = (
        df[meta_cols]
        .groupby("image_path", as_index=False)
        .agg("first")
    )
    pivot_df = (
        df
        .pivot_table(
            index="image_path",
            columns="target_name",
            values="target",
            aggfunc="first"
        )
        .reset_index()
    )
    return meta_df.merge(pivot_df, on="image_path")

def create_dataset_k_fold():
    df = pd.read_csv(DATASET_PATH)
    df = prepare_df(df, METADATA_COLS)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    result = next(kf.split(df), None)
    train = df.iloc[result[0]]
    train_dataset = BiomassDataset(train, IMG_BASE_PATH, METADATA_COLS, TARGET_NAMES)
    val = df.iloc[result[1]]
    val_dataset = BiomassDataset(val, IMG_BASE_PATH, METADATA_COLS, TARGET_NAMES, train=False)
    return train_dataset, val_dataset

def create_dataset(test_size=0.2, seed=42):
    df = pd.read_csv(DATASET_PATH)
    df = prepare_df(df, METADATA_COLS)
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        shuffle=True,
        random_state=seed
    )

    train_dataset = BiomassDataset(train_df, IMG_BASE_PATH, METADATA_COLS, TARGET_NAMES, train=True)
    val_dataset = BiomassDataset(val_df, IMG_BASE_PATH, METADATA_COLS, TARGET_NAMES, train=True)

    return train_dataset, val_dataset


def main():
    seed_everything(seed=seed)
    train_dataset, val_dataset = create_dataset_k_fold() if USE_K_FOLD else create_dataset(seed=seed)
    train_data_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE)
    val_data_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    backbone = DinoBackbone("vit_large_patch14_dinov2")
    backbone_out_dims = get_backbone_out_dims(backbone)
    print("Detected feature dims:", backbone_out_dims)

    model = MasModel(
        backbone=backbone,
        backbone_out_dims=backbone_out_dims,
        n_targets=5,
        dropout_output=0.2,
        pool_type="gem",
    )

    optimizer = torch.optim.Adam([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": model.pool.parameters(), "lr": 5e-4},
        {"params": model.head.parameters(), "lr": 1e-3},
    ])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=N_EPOCHS * len(train_data_loader),
        eta_min=1e-6,
    )

    forward = RegressionForward(
        loss_function=nn.MSELoss(),
        output_key="preds",
        input_key="targets",
    )


    lightning_model = LitRegressionTrainer(
        model=model,
        forward=forward,
        optimizer=optimizer,
        scheduler=scheduler,
        scheduler_params=scheduler.state_dict(),
        batch_key="specs",
        metric_input_key="targets",
        metric_output_key="preds",
        val_metrics=MetricCollection({
            name: cls()
            for name, cls in KEY2REGRESSION_METRICS.items()
        }),
        train_metrics=MetricCollection({
            name: cls()
            for name, cls in KEY2REGRESSION_METRICS.items()
        }),
    )

    wandb_config = WanDBConfig(name="test-run")
    ckpt_dir = os.path.join("logdirs", wandb_config.name, "checkpoints")

    wandb_logger = WandbLogger(
        save_dir=ckpt_dir,
        project=wandb_config.project,
        entity=wandb_config.entity,
        name=wandb_config.name,
        log_model=wandb_config.log_model,
    )

    callback_config = CallbackConfig()
    callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        save_top_k=callback_config.n_checkpoints_to_save,
        mode=callback_config.metric_mode,
        monitor=callback_config.monitor,
        save_last=callback_config.save_last,
        save_on_exception=callback_config.save_on_exception,
        auto_insert_metric_name=callback_config.auto_insert_metric_name,
        save_weights_only=callback_config.save_weights_only,
        save_on_train_epoch_end=callback_config.save_on_train_epoch_end,
        every_n_epochs=callback_config.every_n_epochs,
    )

    if torch.cuda.is_available():
        accelerator = "gpu"
        devices = 1
    elif torch.backends.mps.is_available():
        accelerator = "mps"
        devices = 1
        print("MPS device found.")
    else:
        accelerator = "cpu"
        devices = 1

    trainer = lightning.Trainer(
        accelerator=accelerator,
        devices=devices,
        precision="bf16-mixed",
        strategy="auto",
        max_epochs=N_EPOCHS,
        logger=wandb_logger,
        log_every_n_steps=callback_config.every_n_epochs,
        val_check_interval=callback_config.every_n_epochs,
        callbacks=[callback,],
        # gradient_clip_val=cfg.training.trainer.gradient_clip_val
    )

    trainer.fit(
        model=lightning_model,
        train_dataloaders=train_data_loader,
        val_dataloaders=val_data_loader,
    )
    final_model_path = os.path.join(ckpt_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    wandb.finish()

if __name__ == "__main__":
    main()
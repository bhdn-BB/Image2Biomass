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


from src.inference.multi_feature_regressor import MultiTargetRegressorV2
from src.models.auxiliary_forward import AuxiliaryRegressionForward
from .config import WanDBConfig, CallbackConfig, seed
from src.datasets.biomass_dataset import BiomassDataset
from src.trainers.lit_trainer import LitRegressionTrainer
from src.metrics.regression_metrics import KEY2REGRESSION_METRICS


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
USE_K_FOLD = True
N_FOLDS = 5
BATCH_SIZE = 2
N_EPOCHS = 10
PATCH_SIZE = 520
PATCH_OVERLAP = 16

AUX_LOSS_WEIGHTS = {
    'consistency': 0.1,
    'total_sum': 0.15,
    'correlation': 0.05,
    'smoothness': 0.05,
}


FUSION_TYPE = 'gated'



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


def create_dataset_k_fold(df, fold_idx, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(kf.split(df))
    train_idx, val_idx = folds[fold_idx]

    train = df.iloc[train_idx]
    train_dataset = BiomassDataset(train, IMG_BASE_PATH, METADATA_COLS, TARGET_NAMES)

    val = df.iloc[val_idx]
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


def train_fold(fold_idx, df):
    print(f"\n{'=' * 50}")
    print(f"Training Fold {fold_idx + 1}/{N_FOLDS}")
    print(f"{'=' * 50}\n")

    train_dataset, val_dataset = create_dataset_k_fold(df, fold_idx, n_splits=N_FOLDS)
    train_data_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_data_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=2)

    model = MultiTargetRegressorV2(
        dino_model_name="vit_large_patch14_dinov2",
        siglip_model_name="vit_so400m_patch14_siglip_384",
        pretrained=True,
        dropout=0.2,
        freeze_backbone=False,
        num_heads=8,
        n_targets=len(TARGET_NAMES),
        use_auxiliary_losses=True,
        fusion_type=FUSION_TYPE
    )

    optimizer = torch.optim.AdamW([
        {"params": model.dino_backbone.parameters(), "lr": 1e-5, "weight_decay": 0.01},
        {"params": model.siglip_backbone.parameters(), "lr": 1e-5, "weight_decay": 0.01},
        {"params": model.dino_proj.parameters(), "lr": 5e-4, "weight_decay": 0.01},
        {"params": model.siglip_proj.parameters(), "lr": 5e-4, "weight_decay": 0.01},
        {"params": model.fusion.parameters(), "lr": 5e-4, "weight_decay": 0.01},
        {"params": model.heads.parameters(), "lr": 1e-3, "weight_decay": 0.01},
    ])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=N_EPOCHS * len(train_data_loader),
        eta_min=1e-6,
    )

    forward = AuxiliaryRegressionForward(
        loss_function=nn.MSELoss(),
        output_key="preds",
        input_key="targets",
        batch_key="image",
        aux_loss_weights=AUX_LOSS_WEIGHTS
    )

    lightning_model = LitRegressionTrainer(
        model=model,
        forward=forward,
        optimizer=optimizer,
        scheduler=scheduler,
        scheduler_params={'interval': 'step'},
        batch_key="image",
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

    wandb_config = WanDBConfig(name=f"biomass-auxloss-fold-{fold_idx}")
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
        filename='best-{epoch:02d}-{val_loss:.4f}',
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
        log_every_n_steps=10,
        val_check_interval=1.0,
        callbacks=[callback],
        gradient_clip_val=1.0,
        accumulate_grad_batches=2,
    )

    trainer.fit(
        model=lightning_model,
        train_dataloaders=train_data_loader,
        val_dataloaders=val_data_loader,
    )

    final_model_path = os.path.join(ckpt_dir, f"final_model_fold_{fold_idx}.pth")
    torch.save(model.state_dict(), final_model_path)
    wandb.finish()

    return final_model_path


def main():
    seed_everything(seed=seed)

    df = pd.read_csv(DATASET_PATH)
    df = prepare_df(df, METADATA_COLS)

    if USE_K_FOLD:
        fold_models = []
        for fold_idx in range(N_FOLDS):
            model_path = train_fold(fold_idx, df)
            fold_models.append(model_path)

        print(f"\n{'=' * 70}")
        print(f"Training completed for all {N_FOLDS} folds!")
        print(f"{'=' * 70}\n")
        print("Saved models:")
        for i, path in enumerate(fold_models):
            print(f"   Fold {i + 1}: {path}")
        print(f"\n{'=' * 70}\n")
    else:
        train_dataset, val_dataset = create_dataset(seed=seed)
        train_data_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
        val_data_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=2)

        model = MultiTargetRegressorV2(
            dino_model_name="vit_large_patch14_dinov2",
            siglip_model_name="vit_so400m_patch14_siglip_384",
            pretrained=True,
            dropout=0.2,
            freeze_backbone=False,
            num_heads=8,
            n_targets=len(TARGET_NAMES),
            use_auxiliary_losses=True,
            fusion_type=FUSION_TYPE
        )

        optimizer = torch.optim.AdamW([
            {"params": model.dino_backbone.parameters(), "lr": 1e-5, "weight_decay": 0.01},
            {"params": model.siglip_backbone.parameters(), "lr": 1e-5, "weight_decay": 0.01},
            {"params": model.dino_proj.parameters(), "lr": 5e-4, "weight_decay": 0.01},
            {"params": model.siglip_proj.parameters(), "lr": 5e-4, "weight_decay": 0.01},
            {"params": model.fusion.parameters(), "lr": 5e-4, "weight_decay": 0.01},
            {"params": model.heads.parameters(), "lr": 1e-3, "weight_decay": 0.01},
        ])

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=N_EPOCHS * len(train_data_loader),
            eta_min=1e-6,
        )

        forward = AuxiliaryRegressionForward(
            loss_function=nn.MSELoss(),
            output_key="preds",
            input_key="targets",
            batch_key="image",
            aux_loss_weights=AUX_LOSS_WEIGHTS
        )

        lightning_model = LitRegressionTrainer(
            model=model,
            forward=forward,
            optimizer=optimizer,
            scheduler=scheduler,
            scheduler_params={'interval': 'step'},
            batch_key="image",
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

        wandb_config = WanDBConfig(name="biomass-auxloss-single-run")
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
            filename='best-{epoch:02d}-{val_loss:.4f}',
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
            log_every_n_steps=10,
            val_check_interval=1.0,
            callbacks=[callback],
            gradient_clip_val=1.0,
            accumulate_grad_batches=2,
        )

        trainer.fit(
            model=lightning_model,
            train_dataloaders=train_data_loader,
            val_dataloaders=val_data_loader,
        )

        final_model_path = os.path.join(ckpt_dir, "final_model.pth")
        torch.save(model.state_dict(), final_model_path)
        print(f"\nFinal model saved to: {final_model_path}\n")
        wandb.finish()


if __name__ == "__main__":
    main()
import pandas as pd
from typing import Dict, Any, Tuple
from torch.utils.data import DataLoader
from src.datasets.biomass_dataset import BiomassDataset
from src.augmentations.image_augmentation import get_image_augmentations


def create_datasets(
        df: pd.DataFrame,
        cfg: Dict[str, Any],
) -> Tuple[BiomassDataset, BiomassDataset]:
    train_dataset = BiomassDataset(
        df,
        cfg['base_path'],
        cfg['metadata'],
        train=True,
        transform=get_image_augmentations(),
        mixup_params=None
    )
    val_dataset = BiomassDataset(
        df,
        cfg['base_path'],
        cfg['metadata'],
        train=False,
        transform=None,
        mixup_params=None
    )
    return train_dataset, val_dataset

def create_dataloaders(
        train_dataset: BiomassDataset,
        val_dataset: BiomassDataset,
        cfg: Dict[str, Any],
) -> Tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        num_workers=cfg['num_workers'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg['batch_size'],
        num_workers=cfg['num_workers'],
        shuffle=False
    )
    return train_loader, val_loader

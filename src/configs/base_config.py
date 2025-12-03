import torch

class BaseConfig:
    seed = 42
    data = {
        'train_csv': '/kaggle/input/csiro-biomass/train.csv',
        'train_image_dir': '/kaggle/input/csiro-biomass/train',
        'val_csv': '/kaggle/input/csiro-biomass/test.csv',
        'val_image_dir': '/kaggle/input/csiro-biomass/test',
        'num_workers': 1
    }
    model = {
        "backbone_name": "resnet18",
        "pretrained": True,
        "n_targets": 1,
        "pool_type": "gem",
        "dropout_output": 0.1,
    }
    training = {
        "optimizer": {"lr": 1e-3},
        "scheduler": {},
        "loss": torch.nn.MSELoss,
        "metrics": ["mae", "mse", "r2", "ev", 'mape'],
        "n_epochs": 200,
    }
    target_metadata = [
        'Sampling_Date', 'State', 'Species',
        'Pre_GSHH_NDVI', 'Height_Ave_cm', 'target_name'
    ]
    WEIGHTS_R2 = [0.1, 0.1, 0.1, 0.2, 0.5]

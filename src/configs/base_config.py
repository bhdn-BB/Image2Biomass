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








    TRAIN_IMAGES_DIR = '/kaggle/input/csiro-biomass/train'
    TEST_IMAGES_DIR = '/kaggle/input/csiro-biomass/test'

    TRAIN_PATH = '/kaggle/input/csiro-biomass/train.csv'
    TEST_PATH = '/kaggle/input/csiro-biomass/test.csv'

    METADATA = [
        'Sampling_Date', 'State', 'Species',
        'Pre_GSHH_NDVI', 'Height_Ave_cm', 'target_name'
    ]



class CFG:

    training = {
        "optimizer": {"lr": 1e-3},
        "scheduler": {},
        "loss": nn.MSELoss,
        "metrics": ["mae", "rmse"],
        "n_epochs": 5,
    }

cfg = CFG()
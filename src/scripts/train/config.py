from dataclasses import dataclass

seed = 42

@dataclass
class WanDBConfig:
    name: str
    entity: str = ""
    project: str = "Image2Biomass"
    log_model: str = "all"

@dataclass
class CallbackConfig:
    n_checkpoints_to_save: int = 3
    metric_mode: str = "max"
    monitor: str = "val_loss"
    save_last: bool = True
    save_on_exception: bool = True
    auto_insert_metric_name: bool = True
    save_weights_only: bool = True
    save_on_train_epoch_end: bool = True
    every_n_epochs: int = 5
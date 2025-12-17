import pandas as pd
import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from src.inference.inference import Inference
from src.datasets.biomass_dataset import BiomassDataset
from src.models.dino_backbone import DinoBackbone, get_backbone_out_dims
from src.models.regression_head import MasModel

MODEL_PATH = "path/to/final_model.pth"
DATASET_PATH = "/kaggle/input/csiro-biomass/test.csv"
IMG_BASE_PATH = "/kaggle/input/csiro-biomass/"
METADATA_COLS = [
    "sample_id",
    "image_path",
    "target_name",
]
TARGET_NAMES = [
    "Dry_Clover_g",
    "Dry_Dead_g",
    "Dry_Green_g",
    "Dry_Total_g",
    "GDM_g"
]

image_interpolate = lambda image: nn.functional.interpolate(
    image.float() / 255.0,
    size=(518, 518),
    mode="bilinear",
    align_corners=False,
)

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = DinoBackbone("vit_large_patch14_dinov2")
    backbone_out_dims = get_backbone_out_dims(backbone)
    model_cfg = {
        "backbone": backbone,
        "backbone_out_dims": backbone_out_dims,
        "n_targets": 5,
        "dropout_output": 0.2,
        "pool_type": "gem",
    }

    inference = Inference(inference_cfg={'device': device}, quantization_cfg=None)
    model = inference.load_model(MODEL_PATH, model_cfg)
    model.eval()

    df = pd.read_csv(DATASET_PATH)
    dataset = BiomassDataset(df, IMG_BASE_PATH, METADATA_COLS, TARGET_NAMES, train=False)
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False)

    predictions_list = []
    with torch.no_grad():
        for batch in data_loader:
            images, metadata = batch
            interpolated_images = image_interpolate(images)

            if interpolated_images.ndim == 3:
                interpolated_images = interpolated_images.unsqueeze(0)

            preds = model(interpolated_images, return_emb=False)
            predictions_list.append([metadata["sample_id"], preds[1]])
    pred_df = pd.DataFrame(predictions_list, columns=["sample_id","target"])
    pred_df.to_csv("submission.csv", index=False)

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.biomass_dataset import BiomassDataset
from src.models.dino_backbone import DinoBackbone, get_backbone_out_dims
from src.models.regression_head import MasModel

MODEL_PATH = "path/to/final_model.pth"
DATASET_PATH = "/kaggle/input/csiro-biomass/test.csv"
IMG_BASE_PATH = "/kaggle/input/csiro-biomass/"
METADATA_COLS = [
    "image_path",
    "Sampling_Date",
    "State",
    "Species",
    "Pre_GSHH_NDVI",
    "Height_Ave_cm",
]


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = DinoBackbone("vit_large_patch14_dinov2")
    backbone_out_dims = get_backbone_out_dims(backbone)
    model = MasModel(
        backbone=backbone,
        backbone_out_dims=backbone_out_dims,
        n_targets=1,
        dropout_output=0.2,
        pool_type="gem",
    )

    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    df = pd.read_csv(DATASET_PATH)
    dataset = BiomassDataset(df, IMG_BASE_PATH, METADATA_COLS)
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False)

    predictions_list = []
    with torch.no_grad():
        for batch in data_loader:
            preds = model(batch[1:])
            predictions_list.append([batch[:1], preds[1]])
    pred_df = pd.DataFrame(predictions_list, columns=["sample_id","target"])
    pred_df.to_csv("submission.csv", index=False)

import torch
import torch.nn as nn
import timm
from safetensors.torch import load_file

def get_backbone_out_dims(backbone, img_size=518):
    dummy = torch.zeros(1, 3, img_size, img_size)
    with torch.no_grad():
        feature_maps = backbone(dummy)
    return [fm.shape[1] for fm in feature_maps]

class DinoBackbone(nn.Module):
    def __init__(self, device, model_name="vit_large_patch14_dinov2", pretrained=False):
        super().__init__()
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True
        )
        if not pretrained:
            state_dict = load_file(
                "/kaggle/input/dinov2-weights/other/default/1/model.safetensors",
                device=str(device)
            )
            self.model.load_state_dict(state_dict, strict=False)

    def forward(self, x):
        return self.model(x)

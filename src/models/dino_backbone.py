import torch
import torch.nn as nn
import timm

def get_backbone_out_dims(backbone, img_size=518):
    dummy = torch.zeros(1, 3, img_size, img_size)
    with torch.no_grad():
        feature_maps = backbone(dummy)
    return [fm.shape[1] for fm in feature_maps]

class DinoBackbone(nn.Module):
    def __init__(self, model_name="vit_large_patch14_dinov2"):
        super().__init__()
        self.model = timm.create_model(
            model_name,
            pretrained=True,
            features_only=True
        )

    def forward(self, x):
        return self.model(x)

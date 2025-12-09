import torch.nn as nn
import timm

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

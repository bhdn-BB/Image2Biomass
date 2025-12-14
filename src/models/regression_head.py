import torch
import torch.nn as nn
from typing import List, Union, Dict
from src.models.g_mean_pooling_blosck import GeMeanPooling

class MasModel(nn.Module):
    def __init__(
        self,
        backbone,
        backbone_out_dims,
        n_targets,
        dropout_output,
        pool_type,
    ):
        super().__init__()
        self.backbone = backbone
        self.emb_dim = sum(backbone_out_dims)
        pooling_dict = {
            'gem': lambda: GeMeanPooling(),
            'avg': lambda: nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(start_dim=1)
            ),
        }
        self.pool = nn.ModuleList(
            [pooling_dict[pool_type]() for _ in backbone_out_dims]
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout_output),
            nn.Linear(self.emb_dim, n_targets)
        )

    def forward(self, x, return_emb):
        y = self.backbone(x)  # [(B, C1, H1, W1), (B, C2, H2, W2), ...]
        y = [p(fmap) for p, fmap in zip(self.pool, y)] # [(B, C1), (B, C2), ...]
        emb = torch.cat(y, dim=1)  # (B, C1 + C2 + ... + Cn)
        preds = self.head(emb)  # (B, n_targets)
        if return_emb:
            return {"preds": preds, "emb": emb}  # "preds": (B, n_targets), "emb": (B, C1 + C2 + ... + Cn)
        return {"preds": preds}
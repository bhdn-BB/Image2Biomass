import torch
import torch.nn as nn
from typing import List, Union, Dict
from g_mean_pooling_blosck import GeMeanPooling

class UniversalRegressor(nn.Module):

    def __init__(
        self,
        backbone: nn.Module,
        backbone_out_dims: List[int],
        n_targets: int,
        dropout_output: float = 0.0,
        pool_type: str = "gem"
    ):
        super().__init__()
        self.backbone = backbone
        self.emb_dim = sum(backbone_out_dims)

        if pool_type.lower() == "gem":
            self.pool = nn.ModuleList([GeMeanPooling() for _ in backbone_out_dims])
        elif pool_type.lower() in ["avg", "adavg"]:
            self.pool = nn.ModuleList([
                nn.Sequential(
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(start_dim=1)
                ) for _ in backbone_out_dims
            ])
        else:
            raise ValueError(f"Unsupported pool_type={pool_type!r}")

        self.head = nn.Sequential(
            nn.Dropout(dropout_output),
            nn.Linear(self.emb_dim, n_targets)
        )

    def forward(
            self,
            x: torch.Tensor,
            return_emb: bool = False
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:

        features = self.backbone(x)

        pooled = [p(fmap) for p, fmap in zip(self.pool, features)]

        emb = torch.cat(pooled, dim=1)

        if return_emb:
            return emb

        preds = self.head(emb)
        return {"preds": preds}

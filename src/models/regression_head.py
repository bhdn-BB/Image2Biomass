import torch
import torch.nn as nn

from src.models.g_mean_pooling_blosck import GeMeanPooling

class MasForward(nn.Module):
    def __init__(
        self,
        loss_function,
        output_key="preds",
        input_key="targets",
        return_emb=False,
    ):
        super().__init__()
        self.loss_function = loss_function
        self.output_key = output_key
        self.input_key = input_key
        self.return_emb = return_emb

    def forward(self, runner, batch, epoch=None):
        specs = torch.nn.functional.interpolate(
            batch,
            size=(518, 518),
            mode="bilinear",
            align_corners=False,
        )
        if specs.dtype == torch.uint8:
            specs = specs.float() / 255.0
        print(specs.dtype, specs.min(), specs.max())

        output = runner.model(specs, return_emb=self.return_emb)

        inputs = {
            "specs": specs,
        }

        losses = {"loss": self.loss_function(output[self.output_key], inputs["specs"])}

        return losses, inputs, output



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
import timm
import torch
from torch import nn

from src.losses.auxiliary import AuxiliaryLosses
from src.models.dino_backbone import DinoBackbone, get_backbone_out_dims
from src.models.fusion.fusion import MultiHeadAttentionFusion


class MultiTargetRegressorV2(nn.Module):

    def __init__(
            self,
            dino_model_name="vit_large_patch14_dinov2",
            siglip_model_name="vit_so400m_patch14_siglip_384",
            pretrained=True,
            dropout=0.1,
            freeze_backbone=False,
            num_heads=8,
            n_targets=5,
            use_auxiliary_losses=True,
            fusion_type='gated'
    ):
        super().__init__()

        self.use_auxiliary_losses = use_auxiliary_losses
        self.fusion_type = fusion_type

        self.dino_backbone = DinoBackbone(dino_model_name)
        self.dino_dim = get_backbone_out_dims(self.dino_backbone)

        self.siglip_backbone = timm.create_model(
            siglip_model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool='avg'
        )
        self.siglip_dim = self.siglip_backbone.num_features

        self.common_dim = max(self.dino_dim, self.siglip_dim)
        self.dino_proj = nn.Linear(self.dino_dim,
                                   self.common_dim) if self.dino_dim != self.common_dim else nn.Identity()
        self.siglip_proj = nn.Linear(self.siglip_dim,
                                     self.common_dim) if self.siglip_dim != self.common_dim else nn.Identity()

        self.fusion = MultiHeadAttentionFusion(
            embed_dim=self.common_dim,
            num_heads=num_heads,
            dropout=dropout,
            fusion_type=fusion_type
        )

        self.dropout = nn.Dropout(dropout)

        def make_head():
            return nn.Sequential(
                nn.Linear(self.common_dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 1),
            )

        self.heads = nn.ModuleList([make_head() for _ in range(n_targets)])
        self.softplus = nn.Softplus(beta=1.0)

        self.aux_losses = AuxiliaryLosses()

        if freeze_backbone:
            for p in self.dino_backbone.parameters():
                p.requires_grad = False
            for p in self.siglip_backbone.parameters():
                p.requires_grad = False

    def forward(self, images, targets=None):

        batch_size = images.shape[0]

        dino_feats = self.dino_backbone(images)
        siglip_feats = self.siglip_backbone(images)

        dino_feats_orig = dino_feats.clone()
        siglip_feats_orig = siglip_feats.clone()

        dino_feats = self.dino_proj(dino_feats)
        siglip_feats = self.siglip_proj(siglip_feats)

        fused_feats, attn_weights = self.fusion(dino_feats, siglip_feats)

        outputs = []
        for head in self.heads:
            out = self.softplus(head(fused_feats))
            outputs.append(out)

        predictions = torch.cat(outputs, dim=1)

        aux_losses_dict = {}
        if targets is not None and self.use_auxiliary_losses:
            aux_losses_dict['consistency'] = self.aux_losses.consistency_loss(
                dino_feats_orig, siglip_feats_orig
            )
            aux_losses_dict['total_sum'] = self.aux_losses.total_sum_loss(
                predictions, targets
            )
            aux_losses_dict['correlation'] = self.aux_losses.correlation_penalty(
                fused_feats
            )
            aux_losses_dict['smoothness'] = self.aux_losses.smoothness_loss(
                predictions
            )
            aux_losses_dict['gdm_consistency'] = self.aux_losses.gdm_consistency_loss(
                predictions, targets
            )
        return predictions, aux_losses_dict
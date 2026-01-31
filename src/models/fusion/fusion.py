import torch
from torch import nn


class MultiHeadAttentionFusion(nn.Module):

    def __init__(
            self,
            embed_dim,
            num_heads=8,
            dropout=0.1,
            fusion_type='gated'
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.embed_dim = embed_dim

        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

        if fusion_type == 'gated':
            self.gate = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, 2),
                nn.Softmax(dim=-1)
            )
        elif fusion_type == 'concat_project':
            self.projection = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 2, embed_dim),
            )
        elif fusion_type == 'cross_attention':
            self.cross_attn_dino_to_siglip = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            self.cross_attn_siglip_to_dino = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            self.norm_cross1 = nn.LayerNorm(embed_dim)
            self.norm_cross2 = nn.LayerNorm(embed_dim)
        elif fusion_type == 'bilinear':
            self.bilinear = nn.Bilinear(embed_dim, embed_dim, embed_dim)
            self.norm_bilinear = nn.LayerNorm(embed_dim)
        elif fusion_type == 'self_attention_pool':
            self.query = nn.Parameter(torch.randn(1, 1, embed_dim))
            self.attn_pool = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )

    def forward(self, dino_embeds, siglip_embeds):
        combined = torch.stack([dino_embeds, siglip_embeds], dim=1)
        attn_output, attn_weights = self.multihead_attn(combined, combined, combined)
        combined = self.norm1(combined + self.dropout(attn_output))
        ffn_output = self.ffn(combined)
        combined = self.norm2(combined + ffn_output)
        dino_updated = combined[:, 0, :]
        siglip_updated = combined[:, 1, :]

        if self.fusion_type == 'gated':
            concat_feats = torch.cat([dino_updated, siglip_updated], dim=1)
            gate_weights = self.gate(concat_feats)  # [batch, 2]

            fused = (gate_weights[:, 0:1] * dino_updated +
                     gate_weights[:, 1:2] * siglip_updated)

        elif self.fusion_type == 'concat_project':
            concat_feats = torch.cat([dino_updated, siglip_updated], dim=1)
            fused = self.projection(concat_feats)

        elif self.fusion_type == 'cross_attention':
            dino_cross, _ = self.cross_attn_dino_to_siglip(
                dino_updated.unsqueeze(1),
                siglip_updated.unsqueeze(1),
                siglip_updated.unsqueeze(1)
            )
            dino_cross = self.norm_cross1(dino_updated + dino_cross.squeeze(1))

            siglip_cross, _ = self.cross_attn_siglip_to_dino(
                siglip_updated.unsqueeze(1),
                dino_updated.unsqueeze(1),
                dino_updated.unsqueeze(1)
            )
            siglip_cross = self.norm_cross2(siglip_updated + siglip_cross.squeeze(1))

            fused = (dino_cross + siglip_cross) / 2

        elif self.fusion_type == 'bilinear':
            bilinear_feat = self.bilinear(dino_updated, siglip_updated)
            fused = self.norm_bilinear(bilinear_feat + dino_updated + siglip_updated)

        elif self.fusion_type == 'self_attention_pool':
            batch_size = combined.size(0)
            query = self.query.expand(batch_size, -1, -1)

            pooled, _ = self.attn_pool(query, combined, combined)
            fused = pooled.squeeze(1)

        else: 
            fused = combined.mean(dim=1)

        return fused, attn_weights
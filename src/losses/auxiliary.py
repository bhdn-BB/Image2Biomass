import torch
import torch.nn.functional as F


class AuxiliaryLosses:

    @staticmethod
    def consistency_loss(dino_feats, siglip_feats):
        dino_norm = F.normalize(dino_feats, p=2, dim=1)
        siglip_norm = F.normalize(siglip_feats, p=2, dim=1)
        cosine_sim = (dino_norm * siglip_norm).sum(dim=1).mean()
        return 1 - cosine_sim

    @staticmethod
    def total_sum_loss(predictions, targets):
        pred_sum = predictions[:, 0] + predictions[:, 1] + predictions[:, 2]
        pred_total = predictions[:, 3]
        target_sum = targets[:, 0] + targets[:, 1] + targets[:, 2]
        target_total = targets[:, 3]
        pred_loss = F.mse_loss(pred_sum, pred_total)
        target_loss = F.mse_loss(target_sum, target_total)
        return pred_loss + 0.1 * target_loss

    @staticmethod
    def correlation_penalty(features):
        features_norm = F.normalize(features, p=2, dim=0)
        corr_matrix = torch.matmul(features_norm.T, features_norm)
        mask = torch.ones_like(corr_matrix) - torch.eye(corr_matrix.size(0), device=corr_matrix.device)
        penalty = (corr_matrix * mask).abs().mean()

        return penalty

    @staticmethod
    def smoothness_loss(predictions):
        return predictions.abs().mean()

    @staticmethod
    def gdm_consistency_loss(predictions, targets):
        pred_green = predictions[:, 2]
        pred_gdm = predictions[:, 4]
        correlation = F.cosine_similarity(pred_green.unsqueeze(1), pred_gdm.unsqueeze(1), dim=0)
        return 1 - correlation.mean()
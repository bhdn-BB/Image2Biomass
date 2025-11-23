import torch
from ..configs import WEIGHTS_R2


class BiomassR2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = torch.tensor(WEIGHTS_R2, dtype=torch.float32)

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor):
        device = y_true.device
        weights = self.weights.to(device)
        r2_scores = []
        for i in range(5):
            y_t = y_true[:, i]
            y_p = y_pred[:, i]
            ss_res = torch.sum((y_t - y_p) ** 2)
            ss_tot = torch.sum((y_t - torch.mean(y_t)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else torch.tensor(0.0, device=device)
            r2_scores.append(r2)
        r2_scores = torch.stack(r2_scores)
        weighted_r2 = torch.sum(r2_scores * weights) / torch.sum(weights)
        return weighted_r2, r2_scores
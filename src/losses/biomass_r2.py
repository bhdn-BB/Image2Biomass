import torch

class BiomassR2(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.weights = torch.tensor(
            weights, dtype=torch.float32
        ).to(self.device)

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor):
        y_w_mean = torch.sum(
            self.weights * y_true, dim=1, keepdim=True
        ) / torch.sum(self.weights)
        ss_res = torch.sum(
            self.weights * (y_true - y_pred) ** 2,
            dim=1,
            keepdim=True
        )
        ss_tot = torch.sum(
            self.weights * (y_true - y_w_mean) ** 2,
            dim=1,
            keepdim=True
        )
        return 1- ss_res / ss_tot
import torch
import torch.nn as nn
import torch.nn.functional as F


class RegressaoLogisticaBinaria(nn.Module):
    def __init__(self, d_in=784):
        super().__init__()
        self.fc = nn.Linear(d_in, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, d_in=784, d_hid=128, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.Tanh(),
            nn.Linear(d_hid, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def perda_exemplo(logits, y, binaria=False, reduction="mean"):
    """ln(1 + exp(-y*z)) com y in {-1, +1} no caso binário; cross-entropy no multiclasse."""
    if binaria:
        y_sinal = 2.0 * y.float() - 1.0
        losses = F.softplus(-y_sinal * logits)
        return losses.mean() if reduction == "mean" else losses
    return F.cross_entropy(logits, y, reduction=reduction)


@torch.no_grad()
def curvatura_exata_logistica(model: RegressaoLogisticaBinaria, X: torch.Tensor, y: torch.Tensor):
    """Calcula perda, ||∇ℓ_i||_2 e tr(∇²ℓ_i) exatos via Prop. 10.5 (incluindo viés)."""
    logits = model(X)
    y_sinal = 2.0 * y.float() - 1.0
    margens = y_sinal * logits
    perdas = F.softplus(-margens)
    norm_sq_aug = (X ** 2).sum(dim=1) + 1.0  # +1 pelo termo de viés da camada linear
    sig_m = torch.sigmoid(margens)
    sig_neg_m = torch.sigmoid(-margens)
    gnorms = sig_neg_m * torch.sqrt(norm_sq_aug)
    traces = sig_m * sig_neg_m * norm_sq_aug
    return perdas.numpy(), gnorms.numpy(), traces.numpy()

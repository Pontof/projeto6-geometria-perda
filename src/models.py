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

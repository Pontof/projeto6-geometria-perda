import torch
import torch.nn as nn
import torch.nn.functional as F_nn


def logistic_loss_grad_hess_fisher(X: torch.Tensor, y: torch.Tensor, theta: torch.Tensor):
    N, D = X.shape
    margins = y * (X @ theta)
    loss = F_nn.softplus(-margins).mean()
    sig_neg_m = torch.sigmoid(-margins)
    grad = -(sig_neg_m.unsqueeze(1) * y.unsqueeze(1) * X).mean(dim=0)
    weights = torch.sigmoid(margins) * sig_neg_m
    H = (X.T * weights) @ X / N
    F = H.clone()
    return loss, grad, H, F


def newton_irls_step(X: torch.Tensor, y: torch.Tensor, theta: torch.Tensor, damping: float = 1e-6):
    loss, grad, H, _ = logistic_loss_grad_hess_fisher(X, y, theta)
    D = theta.shape[0]
    H_reg = H + damping * torch.eye(D, dtype=theta.dtype, device=theta.device)
    step = torch.linalg.solve(H_reg, grad)
    return theta - step, loss.item()


class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        return self.fc2(h)


def get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def set_flat_params(model: nn.Module, flat_params: torch.Tensor):
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat_params[offset:offset + numel].view_as(p))
        offset += numel


def compute_empirical_fisher_and_gn(model: nn.Module, X: torch.Tensor, y: torch.Tensor):
    N = X.shape[0]
    params = list(model.parameters())
    D = sum(p.numel() for p in params)
    logits = model(X)
    C = logits.shape[1]
    probs = torch.softmax(logits, dim=1)

    F_mat = torch.zeros((D, D), dtype=X.dtype, device=X.device)
    G_gn = torch.zeros((D, D), dtype=X.dtype, device=X.device)

    for i in range(N):
        J_i = torch.zeros((C, D), dtype=X.dtype, device=X.device)
        for c in range(C):
            model.zero_grad()
            logits[i, c].backward(retain_graph=True)
            J_i[c] = torch.cat([p.grad.flatten() for p in params])

        p_i = probs[i].detach()
        H_z = torch.diag(p_i) - torch.outer(p_i, p_i)
        gn_i = J_i.T @ H_z @ J_i
        G_gn += gn_i / N
        F_mat += gn_i / N

    return F_mat, G_gn


def damped_natural_gradient_step(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    lr: float = 0.1,
    damping: float = 1e-3
):
    model.zero_grad()
    logits = model(X)
    loss = F_nn.cross_entropy(logits, y)
    loss.backward()

    grad = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
    F_mat, _ = compute_empirical_fisher_and_gn(model, X, y)

    D = grad.shape[0]
    F_damped = F_mat + damping * torch.eye(D, dtype=X.dtype, device=X.device)
    nat_grad = torch.linalg.solve(F_damped, grad)

    theta = get_flat_params(model)
    set_flat_params(model, theta - lr * nat_grad)

    return loss.item(), F_mat
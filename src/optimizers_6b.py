import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from src.fisher import fisher_matvec


def logistic_loss_grad_hess_fisher(X: torch.Tensor, y: torch.Tensor, theta: torch.Tensor):
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X deve ser uma matriz não vazia de exemplos.")
    N, D = X.shape
    if y.shape != (N,) or theta.shape != (D,):
        raise ValueError("Dimensões esperadas: y=(N,) e theta=(D,).")
    if not torch.all((y == 1) | (y == -1)):
        raise ValueError("y deve conter apenas rótulos -1 e +1.")
    margins = y * (X @ theta)
    loss = F_nn.softplus(-margins).mean()
    sig_neg_m = torch.sigmoid(-margins)
    grad = -(sig_neg_m.unsqueeze(1) * y.unsqueeze(1) * X).mean(dim=0)
    weights = torch.sigmoid(margins) * sig_neg_m
    H = (X.T * weights) @ X / N
    F = H.clone()
    return loss, grad, H, F


def newton_irls_step(X: torch.Tensor, y: torch.Tensor, theta: torch.Tensor, damping: float = 1e-6):
    if damping < 0:
        raise ValueError("damping deve ser não negativo.")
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
    params = [p.detach().reshape(-1) for p in model.parameters()]
    if not params:
        raise ValueError("O modelo não possui parâmetros treináveis.")
    return torch.cat(params)


def set_flat_params(model: nn.Module, flat_params: torch.Tensor):
    expected = sum(p.numel() for p in model.parameters())
    if flat_params.ndim != 1 or flat_params.numel() != expected:
        raise ValueError(f"flat_params deve ter exatamente {expected} elementos.")
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            numel = p.numel()
            p.copy_(flat_params[offset:offset + numel].view_as(p))
            offset += numel


def compute_model_fisher_and_gn(model: nn.Module, X: torch.Tensor):
    """Fisher do modelo / Gauss–Newton para entropia cruzada softmax.

    F = (1/N) Σ Jᵀ(diag(p) - ppᵀ)J. Não depende dos rótulos observados;
    portanto, não é a Fisher empírica Σ ∇ℓᵢ∇ℓᵢᵀ.
    """
    N = X.shape[0]
    params = list(model.parameters())
    D = sum(p.numel() for p in params)
    logits = model(X)
    C = logits.shape[1]
    probs = torch.softmax(logits, dim=1)

    G_gn = torch.zeros((D, D), dtype=X.dtype, device=X.device)

    for i in range(N):
        J_i = torch.zeros((C, D), dtype=X.dtype, device=X.device)
        for c in range(C):
            grads = torch.autograd.grad(logits[i, c], params, retain_graph=True)
            J_i[c] = torch.cat([g.reshape(-1) for g in grads])

        p_i = probs[i].detach()
        H_z = torch.diag(p_i) - torch.outer(p_i, p_i)
        gn_i = J_i.T @ H_z @ J_i
        G_gn += gn_i / N

    return G_gn, G_gn


def compute_empirical_fisher_and_gn(model: nn.Module, X: torch.Tensor, y=None):
    """Compatibilidade com a API anterior; calcula Fisher do modelo, não empírica."""
    return compute_model_fisher_and_gn(model, X)


def damped_natural_gradient_step(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    lr: float = 0.1,
    damping: float = 1e-3,
    cg_max_iter: int = 500,
    cg_tol: float = 1e-6,
):
    """Aplica um passo natural amortecido via CG, sem formar Fisher densa.

    Retorna (perda antes do passo, operador Fisher-vetor no ponto avaliado).
    """
    if damping <= 0:
        raise ValueError("damping deve ser positivo para estabilizar Fisher singular.")
    if cg_max_iter <= 0 or cg_tol <= 0:
        raise ValueError("cg_max_iter e cg_tol devem ser positivos.")
    model.zero_grad()
    logits = model(X)
    loss = F_nn.cross_entropy(logits, y)
    loss.backward()

    params = list(model.parameters())
    grad = [p.grad.detach() for p in params]
    mv_fisher = fisher_matvec(model, X)

    def dot(a, b):
        return sum((ai * bi).sum() for ai, bi in zip(a, b))

    def add_scaled(a, b, scale):
        return [ai + scale * bi for ai, bi in zip(a, b)]

    # CG resolve (F + damping I) x = grad sem materializar a matriz d×d.
    solution = [torch.zeros_like(g) for g in grad]
    residual = [g.clone() for g in grad]
    direction = [r.clone() for r in residual]
    residual_sq = dot(residual, residual)
    grad_norm = residual_sq.sqrt()
    if grad_norm.item() > 0:
        for _ in range(cg_max_iter):
            F_direction = mv_fisher(direction)
            product = [fi + damping * di for fi, di in zip(F_direction, direction)]
            denom = dot(direction, product)
            if not torch.isfinite(denom) or denom.item() <= 0:
                raise RuntimeError("CG encontrou curvatura não positiva em Fisher amortecida.")
            alpha = residual_sq / denom
            solution = add_scaled(solution, direction, alpha)
            residual = add_scaled(residual, product, -alpha)
            next_sq = dot(residual, residual)
            if next_sq.sqrt().item() <= cg_tol * grad_norm.item():
                break
            direction = add_scaled(residual, direction, next_sq / residual_sq)
            residual_sq = next_sq
        else:
            raise RuntimeError(f"CG não convergiu em {cg_max_iter} iterações.")

    theta = get_flat_params(model)
    nat_grad = torch.cat([x.reshape(-1) for x in solution])
    set_flat_params(model, theta - lr * nat_grad)

    return loss.item(), mv_fisher

import math
import torch
from src.hvp import grad_norm_and_trace, hutchinson_trace


def test_hutchinson_bate_com_traco_exato():
    torch.manual_seed(0)
    X = torch.randn(40, 5, dtype=torch.float64)
    y = torch.randint(0, 3, (40,))
    w = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)

    loss_fn = lambda: torch.nn.functional.cross_entropy(X @ w, y)

    # 1. Estimativa de Hutchinson com 2000 vetores Rademacher (±1)
    num_vectors = 2000
    gen = torch.Generator().manual_seed(42)
    tr_est = hutchinson_trace(loss_fn, [w], num_vectors=num_vectors, generator=gen)

    # 2. Gabarito: Hessiana completa 15x15 e seu traço exato
    H = torch.autograd.functional.hessian(
        lambda wf: torch.nn.functional.cross_entropy(X @ wf.view(5, 3), y),
        w.detach().flatten(),
    )
    tr_exato = torch.trace(H).item()

    # Tolerância de 3 erros-padrão usando a variância exata da Prop. 10.4
    off_diag_sq = torch.sum(H ** 2).item() - torch.sum(torch.diag(H) ** 2).item()
    std_err = math.sqrt((2.0 * off_diag_sq) / num_vectors)

    assert abs(tr_est - tr_exato) < 3.0 * std_err


def test_grad_norm_and_trace_bate_com_autograd():
    """Confere ||∇L||_2 e tr(∇²L) retornados simultaneamente por grad_norm_and_trace."""
    torch.manual_seed(7)
    X = torch.randn(25, 4, dtype=torch.float64)
    y = torch.randint(0, 3, (25,))
    w = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)

    loss_fn = lambda: torch.nn.functional.cross_entropy(X @ w, y)
    gen = torch.Generator().manual_seed(99)
    gnorm_est, tr_est = grad_norm_and_trace(loss_fn, [w], num_vectors=500, generator=gen)

    g_exact = torch.autograd.grad(loss_fn(), [w])[0]
    gnorm_exact = torch.linalg.norm(g_exact).item()
    assert abs(gnorm_est - gnorm_exact) < 1e-10

    H = torch.autograd.functional.hessian(
        lambda wf: torch.nn.functional.cross_entropy(X @ wf.view(4, 3), y),
        w.detach().flatten(),
    )
    tr_exato = torch.trace(H).item()
    off_diag_sq = torch.sum(H ** 2).item() - torch.sum(torch.diag(H) ** 2).item()
    std_err = math.sqrt((2.0 * off_diag_sq) / 500)
    assert abs(tr_est - tr_exato) < 3.0 * std_err

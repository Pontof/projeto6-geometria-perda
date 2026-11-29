import torch
from src.hvp import grad_norm_and_trace, hutchinson_trace


def test_hutchinson_bate_com_traco_exato():
    torch.manual_seed(0)
    X = torch.randn(40, 5, dtype=torch.float64)
    y = torch.randint(0, 3, (40,))
    w = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)

    loss_fn = lambda: torch.nn.functional.cross_entropy(X @ w, y)

    # 1. Estimativa de Hutchinson com 600 vetores Rademacher (±1)
    gen = torch.Generator().manual_seed(42)
    tr_est = hutchinson_trace(loss_fn, [w], num_vectors=600, generator=gen)

    # 2. Gabarito: Hessiana completa 15x15 e seu traço exato
    H = torch.autograd.functional.hessian(
        lambda wf: torch.nn.functional.cross_entropy(X @ wf.view(5, 3), y),
        w.detach().flatten(),
    )
    tr_exato = torch.trace(H).item()

    assert abs(tr_est - tr_exato) < 0.05


def test_grad_norm_and_trace_consistencia():
    torch.manual_seed(1)
    X = torch.randn(20, 4, dtype=torch.float64)
    y = torch.randint(0, 2, (20,))
    w = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)

    loss_fn = lambda: torch.nn.functional.cross_entropy(X @ w, y)

    # Norma exata do gradiente
    g_exato = torch.autograd.grad(loss_fn(), [w])[0]
    norma_exata = torch.linalg.norm(g_exato).item()

    # Saída combinada
    gen = torch.Generator().manual_seed(7)
    norma_est, tr_est = grad_norm_and_trace(loss_fn, [w], num_vectors=50, generator=gen)

    assert abs(norma_est - norma_exata) < 1e-12
    assert isinstance(tr_est, float)
